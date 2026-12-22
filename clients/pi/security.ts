/**
 * Pure-TS (<0.1ms) fail-closed secret/CAD/symlink-escape firewall and bash churn guard.
 * Zero external dependencies; mirrors apprentice/safety.py plus Pi auth/models-store files.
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

const LOOPBACK_PROBE_RE =
  /\b(?:curl|wget|http|xh|fetch|nc|ncat|invoke-webrequest|invoke-restmethod|iwr|irm)\s+[^\n]*(?:127\.0\.0\.1|localhost|\[::1\]|0\.0\.0\.0):(?:(?:1234|11434)\b|8080(?:\/(?:v1\/|api\/|health\b|completion\b|props\b|slots\b|metrics\b|tokenize\b|embedding\b|infill\b)|\b))/i;
const SHELL_COMPOUND_RE = /[|;&<>`$()]/;
const SIZE_CHURN_RE =
  /^\s*(?:stat\s+(?:-[cfL]\s+\S+\s+|-[a-zA-Z]+\s+)*\S+|wc\s+-[clwmL]+\s+\S+)(?:\s+\S+)*\s*$/;

let cachedEnvForbiddenRaw: string | undefined;
let cachedEnvForbiddenSet: ReadonlySet<string> = DEFAULT_FORBIDDEN_DIRS;
const cwdRealCache = new Map<string, string>();

export interface PathSecurityInspection {
  blocked: string | null;
  unresolved: string;
  realPath: string;
  realCwd: string;
}

export function resolveInputPath(rawPath: string, cwd: string): string {
  const s = rawPath.trim().replace(/^@/, "");
  const expanded =
    s === "~" ? os.homedir() : s.startsWith("~/") || s.startsWith("~\\") ? path.join(os.homedir(), s.slice(2)) : s;
  return path.isAbsolute(expanded) ? path.normalize(expanded) : path.resolve(cwd, expanded);
}

export function isPathWithin(child: string, parent: string): boolean {
  const rel = path.relative(parent, child);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function resolveRealCwdCached(cwdLex: string): string {
  const hit = cwdRealCache.get(cwdLex);
  if (hit !== undefined) return hit;
  let real = cwdLex;
  try {
    real = fs.realpathSync(cwdLex);
  } catch { /* synthetic test cwd */ }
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
  if (!extra?.size) return cachedEnvForbiddenSet;
  const merged = new Set<string>(cachedEnvForbiddenSet);
  for (const s of extra) merged.add(s.toLowerCase());
  return merged;
}

export function checkPathNameSecurity(filePath: string): string | null {
  const name = path.basename(filePath);
  const low = name.toLowerCase();
  const ext = path.extname(low);
  const stem = ext ? low.slice(0, -ext.length) : low;

  if (FORBIDDEN_CAD_EXTENSIONS.has(ext)) return `ZERO_ADHOC_CAD_PARSING blocks raw CAD/mesh file: ${name}`;
  if (
    low === ".env" ||
    low.startsWith(".env.") ||
    (ext === ".env" && !low.endsWith(".example.env") && !low.endsWith(".sample.env") && !low.endsWith(".template.env"))
  ) {
    return `Credential file blocked: ${name}`;
  }
  if (SECRET_FILENAMES.has(low) || SECRET_EXTENSIONS.has(ext)) return `Secret/key file blocked: ${name}`;
  if (ext !== ".pub" && PRIVATE_KEY_PREFIXES.some((p) => low.startsWith(p))) return `Private SSH key blocked: ${name}`;
  if (SECRET_TEXT_EXTENSIONS.has(ext) && SECRET_NAME_MARKER_RE.test(stem)) return `Potential credential config blocked: ${name}`;
  return null;
}

function checkForbiddenSegments(filePath: string, forbidden: ReadonlySet<string>): string | null {
  for (const part of filePath.split(/[\\/]+/)) {
    if (!part) continue;
    const low = part.toLowerCase();
    if (forbidden.has(low)) return `Forbidden path segment ['${low}'] in ${filePath}`;
  }
  return null;
}

function resolveRealPathStrict(target: string): { real: string | null; isSymlink: boolean; errorCode?: string } {
  let isSymlink = false;
  try {
    isSymlink = fs.lstatSync(target).isSymbolicLink();
  } catch (err: unknown) {
    const code = (err as NodeJS.ErrnoException)?.code;
    if (code === "ELOOP") return { real: null, isSymlink: true, errorCode: "ELOOP" };
    if (code === "ENOENT" || code === "ENOTDIR") {
      const parent = path.dirname(target);
      if (parent && parent !== target) {
        try {
          return { real: path.join(fs.realpathSync(parent), path.basename(target)), isSymlink: false };
        } catch (pErr: unknown) {
          if ((pErr as NodeJS.ErrnoException)?.code === "ELOOP") {
            return { real: null, isSymlink: true, errorCode: "ELOOP" };
          }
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
    if (code === "ELOOP") return { real: null, isSymlink: true, errorCode: "ELOOP" };
    if (isSymlink) {
      try {
        return { real: path.resolve(path.dirname(target), fs.readlinkSync(target)), isSymlink: true, errorCode: code };
      } catch {
        return { real: null, isSymlink: true, errorCode: code || "UNRESOLVABLE" };
      }
    }
    return { real: target, isSymlink: false, errorCode: code };
  }
}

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
  const deny = (blocked: string, realPath = unresolved): PathSecurityInspection => ({
    blocked, unresolved, realPath, realCwd,
  });

  const rawErr = checkPathNameSecurity(unresolved) || checkForbiddenSegments(unresolved, forbidden);
  if (rawErr) return deny(rawErr);

  const { real, isSymlink, errorCode } = resolveRealPathStrict(unresolved);
  if (!real) return deny(`Unresolvable or cyclic symlink blocked (${errorCode || "SYMLINK"}): ${rawPath}`);

  const realNameErr = checkPathNameSecurity(real);
  if (realNameErr) return deny(`${realNameErr} (via symlink ${path.basename(unresolved)})`, real);
  const realSegErr = checkForbiddenSegments(real, forbidden);
  if (realSegErr) return deny(realSegErr, real);

  const insideCwd = isPathWithin(unresolved, cwdLex) || isPathWithin(unresolved, realCwd);
  if (isSymlink && insideCwd && !isPathWithin(real, realCwd)) {
    return deny(`Symlink escape outside workspace blocked: ${rawPath} -> ${real}`, real);
  }
  return { blocked: null, unresolved, realPath: real, realCwd };
}

export function checkPathSecurity(rawPath: string, cwd: string, extraForbidden?: ReadonlySet<string>): string | null {
  return inspectPathSecurity(rawPath, cwd, extraForbidden).blocked;
}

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

export const isImageExtension = (filePath: string): boolean => IMAGE_EXTENSIONS.has(path.extname(filePath).toLowerCase());
export const isBinaryExtension = (filePath: string): boolean => BINARY_EXTENSIONS.has(path.extname(filePath).toLowerCase());

export function hasBinaryNul(buf: Buffer): boolean {
  const len = Math.min(buf.length, 4096);
  if (len >= 2 && ((buf[0] === 0xff && buf[1] === 0xfe) || (buf[0] === 0xfe && buf[1] === 0xff))) return false;
  return buf.subarray(0, len).includes(0);
}
