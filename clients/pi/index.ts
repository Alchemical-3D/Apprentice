/**
 * Native Pi Extension entrypoint for Apprentice (`~/.pi/agent/extensions/apprentice/index.ts`).
 * Direct ExtensionAPI integration: zero MCP adapter, single warm Python worker,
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
export { checkBashCommand, checkPathSecurity, inspectPathSecurity, READ_FLOOR_BYTES } from "./security.ts";
export { executeSmartRead } from "./read-core.ts";
export { SeamRegistry } from "./tools.ts";

export default function apprenticePiExtension(pi: ExtensionAPI): void {
  const worker = new ApprenticeWorker(undefined, path.dirname(fileURLToPath(import.meta.url)));
  const policy = new SessionPolicy(worker.config.cacheDir);
  const seams = new SeamRegistry();
  let bashHook = new BashHookManager();

  const updateStatus = (ctx: ExtensionContext | undefined) => {
    if (ctx?.hasUI) ctx.ui.setStatus("apprentice", policy.formatStatus());
  };

  const onProcessExit = () => {
    worker.stopSync();
    bashHook.cleanup();
  };
  process.once("exit", onProcessExit);

  registerCoreTools(pi, { worker, policy, initialCwd: process.cwd(), onStatusUpdate: updateStatus });
  void seams;

  pi.on("session_start", (_event, ctx) => {
    bashHook.cleanup();
    bashHook = new BashHookManager(ctx.sessionManager?.getSessionId?.());
    policy.setModel(ctx.model);
    policy.syncHostGate(true);
    updateStatus(ctx);
    worker.warmup();
  });

  pi.on("model_select", (event, ctx) => {
    policy.setModel(event.model);
    updateStatus(ctx);
  });

  pi.on("tool_call", (event) => {
    return isToolCallEventType("bash", event) ? bashHook.handleToolCall(event.input.command) : undefined;
  });

  pi.on("tool_result", async (event, ctx) => {
    if (!isBashToolResult(event)) return undefined;
    if (ctx?.model) policy.setModel(ctx.model);
    const sieved = await bashHook.handleToolResult(event, { worker, policy, signal: ctx.signal });
    if (!sieved) return undefined;
    updateStatus(ctx);
    return { content: sieved.content, structuredContent: sieved.structuredContent as any };
  });

  pi.on("session_shutdown", async (_event, ctx) => {
    process.removeListener("exit", onProcessExit);
    if (ctx?.hasUI) ctx.ui.setStatus("apprentice", undefined);
    bashHook.cleanup();
    await worker.stop();
  });
}
