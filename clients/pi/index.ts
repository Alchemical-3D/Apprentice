/**
 * Native Pi Extension entrypoint for Apprentice (`~/.pi/agent/extensions/apprentice/index.ts`).
 * Ultra-low-latency direct ExtensionAPI integration: zero MCP adapter, single warm Python worker,
 * zero system-prompt bloat, zero-token status bar, clean shutdown cleanup.
 */
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  isBashToolResult,
  isToolCallEventType,
  type ExtensionAPI,
  type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { BashHookManager } from "./bash-hook.ts";
import { SessionPolicy } from "./policy.ts";
import { SeamRegistry, registerCoreTools } from "./tools.ts";
import { ApprenticeWorker } from "./worker.ts";

export { ApprenticeWorker, resolveRuntimeConfig } from "./worker.ts";
export { BashHookManager } from "./bash-hook.ts";
export { SessionPolicy, classifyPiModel } from "./policy.ts";
export { checkBashCommand, checkPathSecurity, READ_FLOOR_BYTES } from "./security.ts";
export { executeSmartRead } from "./read-core.ts";
export { SeamRegistry } from "./tools.ts";

export default function apprenticePiExtension(pi: ExtensionAPI): void {
  const extDir = path.dirname(fileURLToPath(import.meta.url));
  const worker = new ApprenticeWorker(undefined, extDir);
  const policy = new SessionPolicy(worker.config.cacheDir);
  const seams = new SeamRegistry();
  let bashHook = new BashHookManager();

  const updateStatus = (ctx: ExtensionContext | undefined) => {
    if (ctx?.hasUI) {
      ctx.ui.setStatus("apprentice", policy.formatStatus());
    }
  };

  // Emergency synchronous cleanup on unexpected process exit (guarantees zero orphan PIDs / temp dirs).
  const onProcessExit = () => {
    worker.stopSync();
    bashHook.cleanup();
  };
  process.once("exit", onProcessExit);

  registerCoreTools(pi, { worker, policy, initialCwd: process.cwd() });

  // Future seams placeholder: `seams` stays ready for draft/compaction/governance extensions.
  void seams;

  pi.on("session_start", (_event, ctx) => {
    bashHook.cleanup();
    const sid = ctx.sessionManager?.getSessionId?.();
    bashHook = new BashHookManager(sid);
    policy.setModel(ctx.model);
    policy.syncHostGate(true);
    updateStatus(ctx);
    // Pre-warm persistent worker in background behind Pi's initial turn to eliminate first-call cold start.
    worker.warmup();
  });

  pi.on("model_select", (event, ctx) => {
    policy.setModel(event.model);
    updateStatus(ctx);
  });

  pi.on("tool_call", (event) => {
    if (isToolCallEventType("bash", event)) {
      return bashHook.handleToolCall(event.input.command);
    }
    return undefined;
  });

  pi.on("tool_result", async (event, ctx) => {
    if (!isBashToolResult(event)) return undefined;
    if (ctx?.model) policy.setModel(ctx.model);
    const sieved = await bashHook.handleToolResult(
      {
        input: event.input,
        content: event.content,
        details: event.details,
        structuredContent: event.structuredContent,
        isError: event.isError,
      },
      { worker, policy, signal: ctx.signal },
    );
    if (!sieved) return undefined;
    updateStatus(ctx);
    return {
      content: sieved.content,
      structuredContent: sieved.structuredContent as any,
    };
  });

  pi.on("session_shutdown", async (_event, ctx) => {
    process.removeListener("exit", onProcessExit);
    if (ctx?.hasUI) {
      ctx.ui.setStatus("apprentice", undefined);
    }
    bashHook.cleanup();
    await worker.stop();
  });
}
