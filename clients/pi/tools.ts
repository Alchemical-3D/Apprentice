/**
 * Pi ToolDefinitions (`read` override, `apprentice_review`, `apprentice_runtime`)
 * plus a clean typed extension seam registry for future features (`draft`, `compaction`, `governance`).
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

/**
 * Clean future extension seams (Day-1 registry only; zero eager coupling to draft/compaction/governance).
 */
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
  offset: Type.Optional(Type.Number({ description: "Line number to start reading from (1-indexed)" })),
  limit: Type.Optional(Type.Number({ description: "Maximum number of lines to read" })),
  task: Type.Optional(Type.String({ description: "Optional targeted question/symbol query for >=4KB files" })),
  mode: Type.Optional(
    Type.Union([
      Type.Literal("auto"),
      Type.Literal("outline"),
      Type.Literal("extract"),
      Type.Literal("sieve"),
      Type.Literal("slice"),
      Type.Literal("answer"),
    ]),
  ),
});

const readOutputSchema = Type.Union([
  Type.String(),
  Type.Object({
    type: Type.Literal("image"),
    data: Type.String(),
    mimeType: Type.String(),
    note: Type.String(),
  }),
]);

const reviewSchema = Type.Object({
  repo: Type.Optional(Type.String({ description: "Absolute repository path (defaults to cwd)" })),
  files: Type.Optional(Type.Array(Type.String(), { description: "Optional file paths to review" })),
  include_git_diff: Type.Optional(Type.Boolean({ description: "Include dirty git diff (default true)" })),
  focus: Type.Optional(
    Type.String({
      description: "Compound checks via '+', e.g. 'gpu+tests:tests/test_x.py+validators', 'tests:tests/', or 'validators'",
    }),
  ),
  deep: Type.Optional(Type.Boolean({ description: "Exclusive Tier-L deep review (requires async_job=true)" })),
  async_job: Type.Optional(Type.Boolean({ description: "Run asynchronously and collect via apprentice_runtime" })),
});

const runtimeSchema = Type.Object({
  action: Type.Optional(
    Type.Union([
      Type.Literal("status"),
      Type.Literal("on"),
      Type.Literal("0gpu"),
      Type.Literal("off"),
      Type.Literal("calibrate"),
      Type.Literal("collect"),
      Type.Literal("jobs"),
    ]),
  ),
  user_confirmed: Type.Optional(Type.Boolean({ description: "Set true when user explicitly confirms GPU/lifecycle action" })),
  job_ids: Type.Optional(Type.Array(Type.String(), { description: "Async job IDs to collect" })),
  wait_seconds: Type.Optional(Type.Number({ description: "Seconds to wait when collecting async jobs (0..50)" })),
  profile: Type.Optional(Type.String({ description: "Optional backend profile name" })),
});

function refreshUiStatus(ctx: ExtensionContext | undefined, policy: SessionPolicy): void {
  if (ctx?.hasUI) {
    ctx.ui.setStatus("apprentice", policy.formatStatus());
  }
}

export function registerCoreTools(
  pi: ExtensionAPI,
  deps: { worker: ApprenticeWorker; policy: SessionPolicy; initialCwd: string },
): void {
  const { worker, policy, initialCwd } = deps;
  const baseRead = createReadToolDefinition(initialCwd);

  // 1. Native `read` override (preserves Pi's renderer, outputSchema, and image handling)
  const readTool: ToolDefinition<typeof smartReadSchema, any> = {
    name: "read",
    label: "read",
    description:
      "Read a file. Files <4KB (or bounded offset+limit slices <=4KB) read directly; files >=4KB auto-route through Apprentice (outline/extract/sieve/answer) with exact #L anchors.",
    promptSnippet: "Read file contents (auto-routes >=4KB via Apprentice)",
    promptGuidelines: ["Use read directly instead of cat/sed/wc/stat; use offset+limit on #L ranges before edit."],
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
      refreshUiStatus(ctx, policy);
      return {
        content: [{ type: "text", text: outcome.text }],
        structuredContent: outcome.text,
        details: undefined,
      };
    },
  };
  pi.registerTool(readTool);

  // 2. Native `apprentice_review` tool (compound gpu+tests+validators)
  const reviewTool: ToolDefinition<typeof reviewSchema, any> = {
    name: "apprentice_review",
    label: "apprentice_review",
    description:
      "Compound code review, pytest execution, and repo validators via warm Apprentice worker. Combine checks with '+' in focus (e.g. 'gpu+tests:tests/test_x.py+validators').",
    promptSnippet: "Run compound diff review, tests, and validators",
    parameters: reviewSchema,
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      const cwd = ctx?.cwd || initialCwd;
      if (ctx?.model) policy.setModel(ctx.model);

      const repo = path.resolve(cwd, params.repo || cwd);
      if (Array.isArray(params.files)) {
        for (const f of params.files) {
          const secErr = checkPathSecurity(f, repo);
          if (secErr) {
            throw new Error(`[APPRENTICE_SECURITY_BLOCKED] ${secErr}`);
          }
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
      refreshUiStatus(ctx, policy);
      return {
        content: [{ type: "text", text: JSON.stringify(resp, null, 2) }],
        details: { status: resp.status, tier: resp.tier },
      };
    },
  };
  pi.registerTool(reviewTool);

  // 3. Native `apprentice_runtime` tool (status, 0gpu/on/off, worker/cache health)
  const runtimeTool: ToolDefinition<typeof runtimeSchema, any> = {
    name: "apprentice_runtime",
    label: "apprentice_runtime",
    description:
      "Inspect Apprentice local backend/worker status or toggle session mode ('status', 'on', '0gpu', 'off', 'calibrate', 'collect', 'jobs').",
    promptSnippet: "Inspect or toggle Apprentice runtime and GPU gate",
    parameters: runtimeSchema,
    async execute(_toolCallId, params, signal, _onUpdate, ctx) {
      if (ctx?.model) policy.setModel(ctx.model);
      const action = params.action || "status";

      if (action === "0gpu") policy.setUserOverride("0gpu");
      else if (action === "off") policy.setUserOverride("off");
      else if (action === "on") policy.setUserOverride("on");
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
      refreshUiStatus(ctx, policy);

      const enriched = {
        ...resp,
        pi_worker: worker.health(),
        pi_policy: policy.getStats(),
      };
      return {
        content: [{ type: "text", text: JSON.stringify(enriched, null, 2) }],
        details: { action, tier: resp.tier },
      };
    },
  };
  pi.registerTool(runtimeTool);
}
