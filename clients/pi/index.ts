/**
 * Native Pi Extension entrypoint for Apprentice (`~/.pi/agent/extensions/apprentice/index.ts`).
 * Direct ExtensionAPI integration: zero MCP adapter, single warm Python worker,
 * collapsed UI badges, line-aware bash sieve, silent post-edit syntax guard, zero-token status bar.
 */
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  isBashToolResult,
  isEditToolResult,
  isToolCallEventType,
  isWriteToolResult,
  type ExtensionAPI,
  type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { Text } from "@earendil-works/pi-tui";
import { AsyncCoordinator } from "./async.ts";
import { BashHookManager } from "./bash-hook.ts";
import { SessionPolicy } from "./policy.ts";
import { checkEditedFileSyntax } from "./read-core.ts";
import { registerCoreTools } from "./tools.ts";
import { ApprenticeWorker } from "./worker.ts";

export { ApprenticeWorker, resolveRuntimeConfig } from "./worker.ts";
export { AsyncCoordinator, capPushPayload, extractSpeculativeDefects, isSpeculativeCodeFile } from "./async.ts";
export { BashHookManager } from "./bash-hook.ts";
export { SessionPolicy, classifyPiModel, isSplitCompute, normalizeEndpoint } from "./policy.ts";
export { checkBashCommand, checkPathSecurity, inspectPathSecurity, READ_FLOOR_BYTES } from "./security.ts";
export { checkEditedFileSyntax, executeApprenticeRead, executeSmartRead } from "./read-core.ts";

export default function apprenticePiExtension(pi: ExtensionAPI): void {
  const worker = new ApprenticeWorker(undefined, path.dirname(fileURLToPath(import.meta.url)));
  const policy = new SessionPolicy(worker.config.cacheDir);
  let bashHook = new BashHookManager();
  let lastCtx: ExtensionContext | undefined;

  const updateStatus = (ctx: ExtensionContext | undefined) => {
    if (ctx) lastCtx = ctx;
    const target = ctx ?? lastCtx;
    if (target?.hasUI) target.ui.setStatus("apprentice", policy.formatStatus(asyncCoord.statusBadge()));
  };

  const asyncCoord = new AsyncCoordinator({
    worker,
    policy,
    sendMessage: (msg, options) => pi.sendMessage(msg, options),
    onStatusChange: () => updateStatus(undefined),
    getSpillDir: () => bashHook.getSpillDir(),
    turnBoundaryCoalescing: true,
  });

  pi.registerMessageRenderer("apprentice_async", (message, options, theme) => {
    const details = message.details as { badge?: string } | undefined;
    if (!options.expanded && details?.badge) return new Text(theme.fg("dim", `↳ ${details.badge}`), 0, 0);
    const body = typeof message.content === "string" ? message.content : "";
    return new Text(theme.fg("toolOutput", body), 0, 0);
  });

  const onProcessExit = () => {
    asyncCoord.dispose();
    worker.stopSync();
    bashHook.cleanup();
  };
  process.once("exit", onProcessExit);

  registerCoreTools(pi, { worker, policy, initialCwd: process.cwd(), onStatusUpdate: updateStatus, asyncCoord });

  pi.on("session_start", (_event, ctx) => {
    lastCtx = ctx;
    bashHook.cleanup();
    bashHook = new BashHookManager(ctx.sessionManager?.getSessionId?.());
    policy.setModel(ctx.model);
    policy.syncHostGate(true);
    updateStatus(ctx);
    worker.warmup();
    if (!policy.isDisabled()) {
      const startupProbe = worker
        .callTool("apprentice_runtime", { action: "status" }, { timeoutMs: 5_000, retryOnCrash: false })
        .then(async (resp) => {
          policy.recordWorkerResult(resp);
          updateStatus(ctx);
          const prof = (resp.profile && typeof resp.profile === "object")
            ? (resp.profile as Record<string, unknown>)
            : null;
          // Auto-verify unmeasured Day-1 heuristic degraded_offload (e.g., dual-GPU split-compute
          // where another GPU runs the main LLM) via one bounded empirical calibration probe.
          if (
            policy.effectiveGpuAllowed() &&
            prof?.state === "ONLINE_READY" &&
            prof?.vram_regime === "degraded_offload" &&
            Number(prof?.samples ?? 0) === 0
          ) {
            const cal = await worker.callTool("apprentice_runtime", { action: "calibrate" }, { timeoutMs: 25_000, retryOnCrash: false });
            policy.recordWorkerResult(cal);
            updateStatus(ctx);
          }
        })
        .catch(() => { /* fail-closed: split-compute stays off or keeps conservative heuristic */ });
      policy.setCalibrationWaiter(startupProbe);
    }
  });

  pi.on("agent_start", () => { asyncCoord.onAgentStart(); });
  pi.on("turn_end", async (event) => asyncCoord.onTurnEnd(event as any));
  pi.on("agent_end", () => { asyncCoord.onAgentEnd(); });
  pi.on("agent_settled", () => { asyncCoord.onAgentSettled(); });

  pi.on("model_select", (event, ctx) => {
    policy.setModel(event.model);
    updateStatus(ctx);
  });

  pi.on("tool_call", (event) => {
    return isToolCallEventType("bash", event) ? bashHook.handleToolCall(event.input.command) : undefined;
  });

  pi.on("tool_result", async (event, ctx) => {
    if (isBashToolResult(event)) {
      if (ctx?.model) policy.setModel(ctx.model);
      const sieved = await bashHook.handleToolResult(event, { worker, policy, signal: ctx.signal });
      if (!sieved) return undefined;
      updateStatus(ctx);
      const prevDetails = (event.details && typeof event.details === "object")
        ? (event.details as Record<string, unknown>)
        : {};
      return {
        content: sieved.content,
        structuredContent: sieved.structuredContent as any,
        details: { ...prevDetails, telemetry: sieved.telemetry },
      };
    }

    // Silent-when-clean 0-GPU post-edit syntax guard for .py and .json files
    if ((isEditToolResult(event) || isWriteToolResult(event)) && !event.isError && !policy.isDisabled()) {
      const inp = event.input as Record<string, unknown> | undefined;
      const rawPath = typeof inp?.path === "string" ? inp.path : typeof inp?.file_path === "string" ? inp.file_path : "";
      if (!rawPath) return undefined;
      const diag = await checkEditedFileSyntax(rawPath, { cwd: ctx.cwd, worker });
      if (!diag) {
        asyncCoord.onCodeFileEdited(rawPath, ctx.cwd);
        return undefined;
      }
      const nextContent = [...event.content, { type: "text" as const, text: `\n${diag}` }];
      return {
        content: nextContent,
        ...(event.structuredContent !== undefined ? { structuredContent: event.structuredContent } : {}),
      };
    }

    return undefined;
  });

  pi.on("session_shutdown", async (_event, ctx) => {
    process.removeListener("exit", onProcessExit);
    policy.setCalibrationWaiter(null);
    asyncCoord.dispose();
    if (ctx?.hasUI) ctx.ui.setStatus("apprentice", undefined);
    bashHook.cleanup();
    await worker.stop();
  });
}
