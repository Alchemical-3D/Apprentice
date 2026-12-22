/**
 * Pi ToolDefinitions (`read` override, `apprentice_review`, `apprentice_runtime`)
 * plus a typed extension seam registry for future features (`draft`, `compaction`, `governance`).
 */
import path from "node:path";
import {
  createReadToolDefinition,
  type ExtensionAPI,
  type ExtensionContext,
  type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { type SessionPolicy } from "./policy.ts";
import { executeSmartRead } from "./read-core.ts";
import { checkPathSecurity } from "./security.ts";
import { type ApprenticeWorker } from "./worker.ts";

export type SeamSlot = "draft" | "compaction" | "governance";

export interface ApprenticeSeamContext {
  pi: ExtensionAPI;
  worker: ApprenticeWorker;
  policy: SessionPolicy;
}

export interface ApprenticeFeatureSeam {
  readonly slot: SeamSlot;
  readonly id: string;
  register(ctx: ApprenticeSeamContext): void;
}

export class SeamRegistry {
  private readonly seams = new Map<SeamSlot, ApprenticeFeatureSeam>();

  register(seam: ApprenticeFeatureSeam, ctx: ApprenticeSeamContext): void {
    this.seams.set(seam.slot, seam);
    seam.register(ctx);
  }

  listSlots(): SeamSlot[] {
    return Array.from(this.seams.keys());
  }
}

const smartReadSchema = Type.Object({
  path: Type.String({ description: "Path to the file to read (relative or absolute)" }),
  offset: Type.Optional(Type.Number({ description: "1-indexed start line" })),
  limit: Type.Optional(Type.Number({ description: "Max lines to read" })),
  task: Type.Optional(Type.String({ description: "Optional targeted query for >=4KB files" })),
  mode: Type.Optional(
    Type.Union([
      Type.Literal("auto"), Type.Literal("outline"), Type.Literal("extract"),
      Type.Literal("sieve"), Type.Literal("slice"), Type.Literal("answer"),
    ]),
  ),
});

const readOutputSchema = Type.Union([
  Type.String(),
  Type.Object({ type: Type.Literal("image"), data: Type.String(), mimeType: Type.String(), note: Type.String() }),
]);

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

export function registerCoreTools(
  pi: ExtensionAPI,
  deps: {
    worker: ApprenticeWorker;
    policy: SessionPolicy;
    initialCwd: string;
    onStatusUpdate: (ctx: ExtensionContext | undefined) => void;
  },
): void {
  const { worker, policy, initialCwd, onStatusUpdate } = deps;
  const baseRead = createReadToolDefinition(initialCwd);

  const readTool: ToolDefinition<typeof smartReadSchema, any> = {
    name: "read",
    label: "read",
    description:
      "Read a file (<4KB direct; >=4KB auto-routed via Apprentice with #L anchors). Use offset+limit for exact lines.",
    promptSnippet: "Read files (<4KB direct, >=4KB via Apprentice)",
    promptGuidelines: ["Use read directly; use offset+limit on #L ranges before edit."],
    parameters: smartReadSchema,
    outputSchema: readOutputSchema,
    constrainedSampling: { type: "json_schema", strict: "prefer" },
    renderCall: baseRead.renderCall as any,
    renderResult: baseRead.renderResult as any,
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
      return { content: [{ type: "text", text: outcome.text }], structuredContent: outcome.text, details: undefined };
    },
  };
  pi.registerTool(readTool);

  const reviewTool: ToolDefinition<typeof reviewSchema, any> = {
    name: "apprentice_review",
    label: "apprentice_review",
    description: "Compound diff review, tests, and validators via Apprentice ('gpu+tests:<path>+validators').",
    promptSnippet: "Compound diff review, tests, validators",
    parameters: reviewSchema,
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const cwd = ctx?.cwd || initialCwd;
      if (ctx?.model) policy.setModel(ctx.model);
      const repo = path.resolve(cwd, params.repo || cwd);
      if (Array.isArray(params.files)) {
        for (const f of params.files) {
          const secErr = checkPathSecurity(f, repo);
          if (secErr) throw new Error(`[APPRENTICE_SECURITY_BLOCKED] ${secErr}`);
        }
      }
      policy.syncHostGate();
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
        { signal },
      );
      policy.recordWorkerResult(resp);
      onStatusUpdate(ctx);
      return { content: [{ type: "text", text: JSON.stringify(resp) }], details: { status: resp.status, tier: resp.tier } };
    },
  };
  pi.registerTool(reviewTool);

  const runtimeTool: ToolDefinition<typeof runtimeSchema, any> = {
    name: "apprentice_runtime",
    label: "apprentice_runtime",
    description: "Apprentice status or mode toggle ('status'|'on'|'0gpu'|'off'|'calibrate'|'collect'|'jobs').",
    promptSnippet: "Apprentice status and GPU mode",
    parameters: runtimeSchema,
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      if (ctx?.model) policy.setModel(ctx.model);
      const action = params.action || "status";
      if (action === "0gpu" || action === "off" || action === "on") policy.setUserOverride(action);
      else policy.syncHostGate();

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
      onStatusUpdate(ctx);
      const enriched = { ...resp, pi_worker: worker.health(), pi_policy: policy.getStats() };
      return { content: [{ type: "text", text: JSON.stringify(enriched) }], details: { action, tier: resp.tier } };
    },
  };
  pi.registerTool(runtimeTool);
}
