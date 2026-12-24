/**
 * Pi ToolDefinitions (`read` override, `apprentice_read`, `apprentice_review`, `apprentice_runtime`)
 * with zero-token collapsed UI badges and typed future extension seams (`draft`, `compaction`, `governance`).
 */
import {
  createReadToolDefinition,
  type ExtensionAPI,
  type ExtensionContext,
  type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";
import { type AsyncCoordinator } from "./async.ts";
import { type SessionPolicy } from "./policy.ts";
import { assertSpecsSafe, executeApprenticeRead, executeSmartRead, extractWorkerTelemetry } from "./read-core.ts";
import { resolveInputPath } from "./security.ts";
import { type ApprenticeWorker } from "./worker.ts";

const readModeUnion = Type.Union(
  [
    Type.Literal("auto"), Type.Literal("answer"), Type.Literal("outline"),
    Type.Literal("extract"), Type.Literal("sieve"), Type.Literal("slice"),
  ],
  { description: "Default 'auto' (recommended: routes Q&A to local GPU when online, 0-GPU otherwise)" },
);

const smartReadSchema = Type.Object({
  path: Type.String({ description: "Path to the file to read (relative or absolute)" }),
  offset: Type.Optional(Type.Number({ description: "1-indexed start line" })),
  limit: Type.Optional(Type.Number({ description: "Max lines to read" })),
  task: Type.Optional(Type.String({ description: "Optional targeted question on >=4KB files (auto-uses local GPU when online)" })),
  mode: Type.Optional(readModeUnion),
});

const readOutputSchema = Type.Union([
  Type.String(),
  Type.Object({ type: Type.Literal("image"), data: Type.String(), mimeType: Type.String(), note: Type.String() }),
]);

const apprenticeReadSchema = Type.Object({
  files: Type.Array(Type.String(), { minItems: 1, description: "Files, dirs, or globs (<=40 files) to inspect in one batch" }),
  task: Type.Optional(Type.String({ description: "Targeted question or audit query across these files" })),
  mode: Type.Optional(readModeUnion),
  repo: Type.Optional(Type.String({ description: "Optional repo root (defaults to cwd)" })),
  async_job: Type.Optional(Type.Boolean({ description: "Overlap in background while you do other work; auto-delivered on completion" })),
});

const reviewSchema = Type.Object({
  repo: Type.Optional(Type.String({ description: "Absolute repo path (defaults to cwd)" })),
  files: Type.Optional(Type.Array(Type.String(), { description: "Optional file paths" })),
  include_git_diff: Type.Optional(Type.Boolean({ description: "Include dirty git diff (default true)" })),
  focus: Type.Optional(Type.String({ description: "Compound checks via '+', e.g. 'gpu+tests:tests/test_x.py+validators'" })),
  deep: Type.Optional(Type.Boolean({ description: "Exclusive Tier-L deep review (requires async_job=true)" })),
  async_job: Type.Optional(Type.Boolean({ description: "Run asynchronously and collect via apprentice_runtime" })),
});

const runtimeSchema = Type.Object({
  action: Type.Optional(
    Type.Union([
      Type.Literal("status"), Type.Literal("on"), Type.Literal("0gpu"), Type.Literal("off"),
      Type.Literal("calibrate"), Type.Literal("collect"), Type.Literal("jobs"),
    ]),
  ),
  user_confirmed: Type.Optional(Type.Boolean({ description: "True when user explicitly confirms GPU/lifecycle action" })),
  job_ids: Type.Optional(Type.Array(Type.String(), { description: "Async job IDs to collect" })),
  wait_seconds: Type.Optional(Type.Number({ description: "Wait seconds when collecting async jobs (0..50)" })),
  profile: Type.Optional(Type.String({ description: "Optional backend profile name" })),
});

function asTextComp(last: unknown): Text {
  return last && typeof (last as { setText?: unknown }).setText === "function" ? (last as Text) : new Text("", 0, 0);
}

function renderCompactResult(
  result: { content: Array<{ type: string; text?: string }>; details?: { apprenticeBadge?: string } },
  options: { expanded: boolean },
  theme: any,
  context: { lastComponent?: unknown; isError: boolean },
) {
  const textComp = asTextComp(context.lastComponent);
  const badge = result.details?.apprenticeBadge;
  if (!options.expanded && !context.isError) {
    textComp.setText(badge ? `\n${theme.fg("dim", `↳ ${badge}`)}` : "");
    return textComp;
  }
  const raw = result.content.filter((b) => b.type === "text" && b.text).map((b) => b.text).join("\n");
  textComp.setText(raw ? `\n${theme.fg("toolOutput", raw)}` : "");
  return textComp;
}

export function registerCoreTools(
  pi: ExtensionAPI,
  deps: {
    worker: ApprenticeWorker;
    policy: SessionPolicy;
    initialCwd: string;
    onStatusUpdate: (ctx: ExtensionContext | undefined) => void;
    asyncCoord?: AsyncCoordinator;
  },
): void {
  const { worker, policy, initialCwd, onStatusUpdate, asyncCoord } = deps;
  const baseRead = createReadToolDefinition(initialCwd);

  // 1. Native single-file `read` override (preserves Pi schema, image pipeline, and renderer + collapsed badge)
  const readTool: ToolDefinition<typeof smartReadSchema, any> = {
    name: "read",
    label: "read",
    description:
      "Read one file (<4KB direct; >=4KB via Apprentice with #L anchors). Use offset+limit for exact lines or task for Q&A.",
    promptSnippet: "Read one file (<4KB direct, >=4KB via Apprentice)",
    parameters: smartReadSchema,
    outputSchema: readOutputSchema,
    constrainedSampling: { type: "json_schema", strict: "prefer" },
    renderCall: baseRead.renderCall as any,
    renderResult(result, options, theme, context) {
      const badge = (result.details as { apprenticeBadge?: string } | undefined)?.apprenticeBadge;
      if (!options.expanded && !context.isError && badge) {
        const textComp = asTextComp(context.lastComponent);
        textComp.setText(`\n${theme.fg("dim", `↳ ${badge}`)}`);
        return textComp;
      }
      return baseRead.renderResult ? (baseRead.renderResult as any)(result, options, theme, context) : new Text("", 0, 0);
    },
    async execute(toolCallId, params, signal, onUpdate, ctx) {
      const cwd = ctx?.cwd || initialCwd;
      if (ctx?.model) policy.setModel(ctx.model);
      const outcome = await executeSmartRead(params, { cwd, worker, policy, signal });
      if (outcome.kind === "delegate_native_image") {
        return baseRead.execute(
          toolCallId,
          { path: params.path, offset: params.offset, limit: params.limit },
          signal,
          onUpdate,
          ctx,
        );
      }
      onStatusUpdate(ctx);
      const details: Record<string, unknown> = {};
      if (outcome.badge) details.apprenticeBadge = outcome.badge;
      if (outcome.telemetry) details.telemetry = outcome.telemetry;
      return {
        content: [{ type: "text", text: outcome.text }],
        structuredContent: outcome.text,
        details: Object.keys(details).length > 0 ? details : undefined,
      };
    },
  };
  pi.registerTool(readTool);

  // 2. Multi-file / dir / glob batch `apprentice_read` tool
  const apprenticeReadTool: ToolDefinition<typeof apprenticeReadSchema, any> = {
    name: "apprentice_read",
    label: "apprentice_read",
    description:
      "Read multiple files, dirs, or globs (<=40 files) in one batch via Apprentice (local GPU Q&A when online, 0-GPU extract/outline otherwise).",
    promptSnippet: "Batch-read multiple files/dirs/globs in one call (prefer over repeated read calls)",
    promptGuidelines: [
      "For multi-file audits/questions, call apprentice_read(files=[...], task) once instead of full-file reads.",
    ],
    parameters: apprenticeReadSchema,
    renderCall(args, theme, context) {
      const textComp = asTextComp(context.lastComponent);
      const files = Array.isArray(args?.files) ? args.files : [];
      const scope = files.length > 0 ? (files.length <= 2 ? files.join(", ") : `${files.length} files`) : "batch";
      const modeTag = args?.mode ? ` [${args.mode}]` : "";
      textComp.setText(`${theme.fg("toolTitle", theme.bold("apprentice_read"))} ${theme.fg("accent", scope)}${theme.fg("dim", modeTag)}`);
      return textComp;
    },
    renderResult(result, options, theme, context) {
      return renderCompactResult(result as any, options, theme, context);
    },
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const cwd = ctx?.cwd || initialCwd;
      if (ctx?.model) policy.setModel(ctx.model);
      const outcome = await executeApprenticeRead(params, { cwd, worker, policy, signal });
      if (outcome.submittedJobId) {
        asyncCoord?.trackExplicitJob(outcome.submittedJobId, outcome.submittedKind || "read", `read ${params.files.slice(0, 2).join(", ")}`);
      }
      onStatusUpdate(ctx);
      return {
        content: [{ type: "text", text: outcome.text }],
        details: {
          apprenticeBadge: outcome.badge,
          mode: outcome.mode,
          tier: outcome.tier,
          ...(outcome.telemetry ? { telemetry: outcome.telemetry } : {}),
        },
      };
    },
  };
  pi.registerTool(apprenticeReadTool);

  // 3. Compound `apprentice_review` tool (dirty git diff GPU critic + tests + validators)
  const reviewTool: ToolDefinition<typeof reviewSchema, any> = {
    name: "apprentice_review",
    label: "apprentice_review",
    description: "Review dirty git diff, run tests, and repo validators ('gpu+tests:<path>+validators').",
    promptSnippet: "Review dirty git diff, tests, and validators",
    parameters: reviewSchema,
    renderResult(result, options, theme, context) {
      return renderCompactResult(result as any, options, theme, context);
    },
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const cwd = ctx?.cwd || initialCwd;
      if (ctx?.model) policy.setModel(ctx.model);
      const repo = resolveInputPath(params.repo || cwd, cwd);
      assertSpecsSafe(params.files, repo);
      policy.syncHostGate();
      if (policy.effectiveGpuAllowed() && (params.focus || "").toLowerCase().includes("gpu")) {
        await policy.awaitCalibration(12_000, signal);
      }
      const isSyncGpu = !params.async_job && policy.effectiveGpuAllowed() && (params.focus || "").toLowerCase().includes("gpu");
      const reviewTimeoutMs = params.async_job ? 15_000 : isSyncGpu ? policy.syncGpuCallTimeoutMs() : 60_000;
      const t0 = performance.now();
      const resp = await worker.callTool(
        "apprentice_review",
        {
          repo,
          files: params.files,
          include_git_diff: params.include_git_diff ?? true,
          focus: params.focus || "",
          deep: Boolean(params.deep),
          async_job: Boolean(params.async_job),
        },
        { signal, timeoutMs: reviewTimeoutMs },
      );
      const saved = policy.recordWorkerResult(resp);
      if (resp.status === "submitted" && typeof resp.job_id === "string" && resp.job_id) {
        asyncCoord?.trackExplicitJob(resp.job_id, String(resp.kind || "review"), `review ${params.focus || "diff"}`);
      }
      onStatusUpdate(ctx);
      const verdict = String(resp.verdict || resp.status || "ok");
      const tier = String(resp.tier || "0-GPU");
      const outText = JSON.stringify(resp);
      const telemetry = extractWorkerTelemetry("apprentice_review", resp, saved, performance.now() - t0, {
        mode: params.focus || "diff",
        tier,
        verdict,
        out_bytes: Buffer.byteLength(outText, "utf8"),
      });
      return {
        content: [{ type: "text", text: outText }],
        details: { status: resp.status, tier, apprenticeBadge: `apprentice:review · ${tier} · ${verdict}`, telemetry },
      };
    },
  };
  pi.registerTool(reviewTool);

  // 4. `apprentice_runtime` tool (status, 0gpu/on/off, worker/cache health)
  const runtimeTool: ToolDefinition<typeof runtimeSchema, any> = {
    name: "apprentice_runtime",
    label: "apprentice_runtime",
    description: "Apprentice status or mode toggle ('status'|'on'|'0gpu'|'off'|'calibrate'|'collect'|'jobs').",
    promptSnippet: "Apprentice status and GPU mode",
    parameters: runtimeSchema,
    renderResult(result, options, theme, context) {
      return renderCompactResult(result as any, options, theme, context);
    },
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      if (ctx?.model) policy.setModel(ctx.model);
      const action = params.action || "status";
      if (action === "0gpu" || action === "off" || action === "on") policy.setUserOverride(action);
      else policy.syncHostGate();

      const t0 = performance.now();
      const resp = await worker.callTool(
        "apprentice_runtime",
        {
          action,
          user_confirmed: Boolean(params.user_confirmed),
          job_ids: params.job_ids,
          wait_seconds: params.wait_seconds,
          profile: params.profile,
        },
        { signal, timeoutMs: 30_000 },
      );
      policy.recordWorkerResult(resp);
      if (action === "collect") asyncCoord?.markCollected(params.job_ids);
      onStatusUpdate(ctx);
      const enriched = { ...resp, pi_worker: worker.health(), pi_policy: policy.getStats() };
      const tier = String(resp.tier || "0-GPU");
      const state = resp.backend_state ? ` (${String(resp.backend_state)})` : "";
      const outText = JSON.stringify(enriched);
      const telemetry = extractWorkerTelemetry("apprentice_runtime", resp, 0, performance.now() - t0, {
        mode: action,
        tier,
        out_bytes: Buffer.byteLength(outText, "utf8"),
      });
      return {
        content: [{ type: "text", text: outText }],
        details: { action, tier, apprenticeBadge: `apprentice:runtime · ${action} · ${tier}${state}`, telemetry },
      };
    },
  };
  pi.registerTool(runtimeTool);
}
