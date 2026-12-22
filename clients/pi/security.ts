/**
 * Pure-TS (<0.1ms) fail-closed secret/CAD/symlink-escape firewall and bash churn guard.
 * Zero external dependencies; mirrors apprentice/safety.py plus Pi credential files (auth.json, models-store.json).
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export const READ_FLOOR_BYTES = 4096;

export const FORBIDDEN_CAD_EXTENSIONS: ReadonlySet<string> = new Set([
  ".step", ".stp", ".stl", ".3mf", ".iges", ".igs", ".fcstd",
]);

export const IMAGE_EXTENSIONS: ReadonlySet<string> = new Set([
  ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp",
]);

export const BINARY_EXTENSIONS: ReadonlySet<string> = new Set([
  ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tif", ".tiff", ".psd",
  ".pdf", ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar", ".whl", ".jar", ".class",
  ".pyc", ".pyo", ".so", ".dll", ".dylib", ".exe", ".o", ".a", ".lib", ".wasm",
  ".sqlite", ".sqlite3", ".db", ".bin", ".dat", ".gguf", ".onnx", ".pt", ".pth", ".safetensors",
  ".mp3", ".mp4", ".wav", ".flac", ".avi", ".mov", ".mkv", ".ttf", ".otf", ".woff", ".woff2",
]);

export const DEFAULT_FORBIDDEN_DIRS: ReadonlySet<string> = new Set([
  ".ssh", ".gnupg", ".aws", "credentials",
]);

const PRIVATE_KEY_PREFIXES = ["id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "id_xmss"] as const;
const SECRET_EXTENSIONS: ReadonlySet<string> = new Set([".pem", ".key", ".p12", ".pfx", ".kdbx"]);
const SECRET_FILENAMES: ReadonlySet<string> = new Set([
  ".netrc", "_netrc", ".git-credentials", ".npmrc", ".pypirc",
  "mcp_config.json", "auth.json", "models-store.json",
]);
const SECRET_TEXT_EXTENSIONS: ReadonlySet<string> = new Set([
  ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".txt",
]);
const SECRET_NAME_MARKER_RE =
  /(?:^|[^a-z0-9])(?:secrets?|oauth|tokens?|credentials?|private[_-]?key|client[_-]?secret|local-identity|cloud-account)(?:$|[^a-z0-9])/i;

// Loopback inference probes on local LLM ports (:1234, :11434, :8080)
const LOOPBACK_PROBE_RE =
  /\b(?:curl|wget|http|xh|fetch|nc|ncat|invoke-webrequest|invoke-restmethod|iwr|irm)\b[^\n]*(?:127\.0\.0\.1|localhost|\[::1\]|0\.0\.0\.0):(?:(?:1234|11434)\b|8080(?:\/(?:v1\/|api\/|health\b|completion\b|props\b|slots\b|metrics\b|tokenize\b|embedding\b|infill\b)|\b))/i;

// Standalone file-size/line-count churn commands (strictly single unpiped, unchained invocations)
const SHELL_COMPOUND_RE = /[|;&<>`$()]/;
const SIZE_CHURN_RE =
  /^\s*(?:stat\s+(?:-[cfL]\s+\S+\s+|-[a-zA-Z]+\s+)*\S+|wc\s+-[clwmL]+\s+\S+)(?:\s+\S+)*\s*$/;

export function expandUserPath(rawPath: string): string {
  const cleaned = rawPath.startsWith("@") ? rawPath.slice(1) : rawPath;
  if (cleaned === "~") return os.homedir();
  if (cleaned.startsWith("~/") || cleaned.startsWith("~\\")) {
    return path.join(os.homedir(), cleaned.slice(2));
  }
  return cleaned;
}

export function resolveInputPath(rawPath: string, cwd: string): string {
  const expanded = expandUserPath(rawPath.trim());
  return path.isAbsolute(expanded) ? path.normalize(expanded) : path.resolve(cwd, expanded);
}

export function isPathWithin(child: string, parent: string): boolean {
  const rel = path.relative(parent, child);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

let cachedEnvForbiddenRaw: string | undefined;
let cachedEnvForbiddenSet: ReadonlySet<string> = DEFAULT_FORBIDDEN_DIRS;
const cwdRealCache = new Map<string, string>();

function resolveRealCwdCached(cwd: string): string {
  const cwdLex = path.resolve(cwd);
  const hit = cwdRealCache.get(cwdLex);
  if (hit !== undefined) return hit;
  let real = cwdLex;
  try {
    real = fs.realpathSync(cwdLex);
  } catch {
    // Keep lexical cwd if synthetic
  }
  if (cwdRealCache.size >= 32) cwdRealCache.clear();
  cwdRealCache.set(cwdLex, real);
  return real;
}

export function loadForbiddenSegments(extra?: ReadonlySet<string>): ReadonlySet<string> {
  const envRaw = (process.env.APPRENTICE_FORBIDDEN_SEGMENTS || "").trim();
  if (envRaw !== cachedEnvForbiddenRaw) {
    cachedEnvForbiddenRaw = envRaw;
    if (!envRaw) {
      cachedEnvForbiddenSet = DEFAULT_FORBIDDEN_DIRS;
    } else {
      const segs = new Set<string>(DEFAULT_FORBIDDEN_DIRS);
      for (const tok of envRaw.split(",")) {
        const c = tok.trim().toLowerCase();
        if (c) segs.add(c);
      }
      cachedEnvForbiddenSet = segs;
    }
  }
  if (!extra || extra.size === 0) return cachedEnvForbiddenSet;
  const merged = new Set<string>(cachedEnvForbiddenSet);
  for (const s of extra) merged.add(s.toLowerCase());
  return merged;
}

export function checkPathNameSecurity(filePath: string): string | null {
  const name = path.basename(filePath);
  const nameLow = name.toLowerCase();
  const suffixLow = path.extname(nameLow);
  const stem = suffixLow ? nameLow.slice(0, -suffixLow.length) : nameLow;

  if (FORBIDDEN_CAD_EXTENSIONS.has(suffixLow)) {
    return `ZERO_ADHOC_CAD_PARSING blocks raw CAD/mesh file: ${name}`;
  }

  if (
    nameLow === ".env" ||
    nameLow.startsWith(".env.") ||
    (suffixLow === ".env" &&
      !nameLow.endsWith(".example.env") &&
      !nameLow.endsWith(".sample.env") &&
      !nameLow.endsWith(".template.env"))
  ) {
    return `Credential file blocked: ${name}`;
  }

  if (SECRET_FILENAMES.has(nameLow) || SECRET_EXTENSIONS.has(suffixLow)) {
    return `Secret/key file blocked: ${name}`;
  }

  if (suffixLow !== ".pub") {
    for (const pref of PRIVATE_KEY_PREFIXES) {
      if (nameLow.startsWith(pref)) {
        return `Private SSH key blocked: ${name}`;
      }
    }
  }

  if (SECRET_TEXT_EXTENSIONS.has(suffixLow) && SECRET_NAME_MARKER_RE.test(stem)) {
    return `Potential credential config blocked: ${name}`;
  }

  return null;
}

function checkForbiddenSegments(filePath: string, forbidden: ReadonlySet<string>): string | null {
  const parts = filePath.split(/[\\/]+/);
  for (const part of parts) {
    if (!part) continue;
    const low = part.toLowerCase();
    if (forbidden.has(low)) {
      return `Forbidden path segment ['${low}'] in ${filePath}`;
    }
  }
  return null;
}

function resolveRealPathStrict(target: string): { real: string | null; isSymlink: boolean; errorCode?: string } {
  let isSymlink = false;
  try {
    const lst = fs.lstatSync(target);
    isSymlink = lst.isSymbolicLink();
  } catch (err: unknown) {
    const code = (err as NodeJS.ErrnoException)?.code;
    if (code === "ELOOP") {
      return { real: null, isSymlink: true, errorCode: "ELOOP" };
    }
    if (code === "ENOENT" || code === "ENOTDIR") {
      // File doesn't exist yet; resolve nearest existing ancestor to catch symlinked parent dirs.
      const parent = path.dirname(target);
      if (parent && parent !== target) {
        try {
          const parentReal = fs.realpathSync(parent);
          return { real: path.join(parentReal, path.basename(target)), isSymlink: false };
        } catch (pErr: unknown) {
          const pCode = (pErr as NodeJS.ErrnoException)?.code;
          if (pCode === "ELOOP") return { real: null, isSymlink: true, errorCode: "ELOOP" };
        }
      }
      return { real: target, isSymlink: false };
    }
  }

  try {
    const real = fs.realpathSync(target);
    return { real, isSymlink: isSymlink || real !== path.normalize(target) };
  } catch (err: unknown) {
    const code = (err as NodeJS.ErrnoException)?.code;
    if (code === "ELOOP") {
      return { real: null, isSymlink: true, errorCode: "ELOOP" };
    }
    if (isSymlink) {
      // Dangling symlink: still inspect link target!
      try {
        const linkTarget = fs.readlinkSync(target);
        const resolved = path.resolve(path.dirname(target), linkTarget);
        return { real: resolved, isSymlink: true, errorCode: code };
      } catch {
        return { real: null, isSymlink: true, errorCode: code || "UNRESOLVABLE" };
      }
    }
    return { real: target, isSymlink: false, errorCode: code };
  }
}

export interface PathSecurityInspection {
  blocked: string | null;
  unresolved: string;
  realPath: string;
  realCwd: string;
}

/**
 * Inspect path security and return already-resolved canonical paths so callers
 * avoid duplicate realpathSync syscalls on hot read paths.
 */
export function inspectPathSecurity(
  rawPath: string,
  cwd: string,
  extraForbidden?: ReadonlySet<string>,
): PathSecurityInspection {
  const cwdLex = path.resolve(cwd);
  const realCwd = resolveRealCwdCached(cwdLex);
  if (!rawPath || !rawPath.trim()) {
    return { blocked: "Empty file path blocked.", unresolved: "", realPath: "", realCwd };
  }
  const forbidden = loadForbiddenSegments(extraForbidden);
  const unresolved = resolveInputPath(rawPath, cwdLex);

  // 1. Check raw path name and segments immediately (before touching disk).
  const rawNameErr = checkPathNameSecurity(unresolved);
  if (rawNameErr) return { blocked: rawNameErr, unresolved, realPath: unresolved, realCwd };
  const rawSegErr = checkForbiddenSegments(unresolved, forbidden);
  if (rawSegErr) return { blocked: rawSegErr, unresolved, realPath: unresolved, realCwd };

  // 2. Resolve symlinks and inspect real target.
  const { real, isSymlink, errorCode } = resolveRealPathStrict(unresolved);
  if (!real) {
    return {
      blocked: `Unresolvable or cyclic symlink blocked (${errorCode || "SYMLINK"}): ${rawPath}`,
      unresolved,
      realPath: unresolved,
      realCwd,
    };
  }

  const realNameErr = checkPathNameSecurity(real);
  if (realNameErr) {
    return {
      blocked: `${realNameErr} (via symlink ${path.basename(unresolved)})`,
      unresolved,
      realPath: real,
      realCwd,
    };
  }
  const realSegErr = checkForbiddenSegments(real, forbidden);
  if (realSegErr) return { blocked: realSegErr, unresolved, realPath: real, realCwd };

  // 3. Block symlink escapes: a path located inside cwd whose symlink resolves outside cwd.
  const insideCwdLex = isPathWithin(unresolved, cwdLex) || isPathWithin(unresolved, realCwd);
  if (isSymlink && insideCwdLex && !isPathWithin(real, realCwd)) {
    return {
      blocked: `Symlink escape outside workspace blocked: ${rawPath} -> ${real}`,
      unresolved,
      realPath: real,
      realCwd,
    };
  }

  return { blocked: null, unresolved, realPath: real, realCwd };
}

/**
 * Pure-TS fail-closed path security firewall.
 * Returns null if allowed, or a concise block reason string if blocked.
 */
export function checkPathSecurity(
  rawPath: string,
  cwd: string,
  extraForbidden?: ReadonlySet<string>,
): string | null {
  return inspectPathSecurity(rawPath, cwd, extraForbidden).blocked;
}

/**
 * Pure-TS bash command guard for Pi `tool_call` hook.
 * Blocks redundant loopback LLM probes and standalone size-check churn.
 */
export function checkBashCommand(command: string): string | null {
  const cmd = (command || "").trim();
  if (!cmd) return null;

  if (LOOPBACK_PROBE_RE.test(cmd)) {
    return "[APPRENTICE_GUARD] Direct loopback inference probe (:1234/:11434/:8080) blocked; use apprentice_runtime(action='status') instead.";
  }

  if (!SHELL_COMPOUND_RE.test(cmd) && SIZE_CHURN_RE.test(cmd)) {
    return "[APPRENTICE_GUARD] Standalone size-check churn (wc/stat) blocked; call read(path) directly (auto-routes <4KB fast-path vs >=4KB Apprentice).";
  }

  return null;
}

export function isImageExtension(filePath: string): boolean {
  return IMAGE_EXTENSIONS.has(path.extname(filePath).toLowerCase());
}

export function isBinaryExtension(filePath: string): boolean {
  return BINARY_EXTENSIONS.has(path.extname(filePath).toLowerCase());
}

export function hasBinaryNul(buf: Buffer): boolean {
  const len = Math.min(buf.length, 4096);
  // Allow UTF-16/UTF-32 BOMs
  if (len >= 2) {
    if ((buf[0] === 0xff && buf[1] === 0xfe) || (buf[0] === 0xfe && buf[1] === 0xff)) {
      return false;
    }
  }
  return buf.subarray(0, len).includes(0);
}
