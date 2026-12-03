/**
 * Worker. Loads sparky.wasm and serves POST /draft. POST /weights stores a .spky file in R2.
 * GET /livez, /readyz, and /stats report health.
 *
 * Without a .spky file the worker loads a random model and abstains.
 * Send token_ids from that file's tokenizer. Training runs in Python.
 */

/// <reference types="@cloudflare/workers-types" />

import sparkyWasmModule from "./sparky.wasm";

export interface Env {
  SPARKY_DO: DurableObjectNamespace;
  SPARKY_WEIGHTS?: R2Bucket;
  SPARKY_CHECKPOINT_PREFIX?: string;
  SPARKY_AUTH_TOKEN?: string;
  SPARKY_ALLOW_UNAUTH?: string;
  SPARKY_ALLOWED_SHARDS?: string;
}

interface SparkyWasmExports {
  memory: WebAssembly.Memory;
  _initialize?: () => void;
  sparky_wasm_alloc(n: number): number;
  sparky_wasm_free(ptr: number): void;
  sparky_wasm_init_compact(seed: number, quantMode: number): number;
  sparky_wasm_load_spky(ptr: number, len: number): number;
  sparky_wasm_get_config(outJsonPtr: number, outJsonCap: number): number;
  sparky_wasm_draft_ex(
    toksPtr: number,
    nToks: number,
    modelPtr: number,
    providerPtr: number,
    upstreamPtr: number,
    thinkingPtr: number,
    hasTools: number,
    nMsgs: number,
    reqFlags: number,
    tauOverride: number,
    outJsonPtr: number,
    outJsonCap: number,
  ): number;
  sparky_wasm_draft(
    toksPtr: number,
    nToks: number,
    modelPtr: number,
    providerPtr: number,
    upstreamPtr: number,
    thinkingPtr: number,
    hasTools: number,
    tauOverride: number,
    outJsonPtr: number,
    outJsonCap: number,
  ): number;
  sparky_wasm_stats(outJsonPtr: number, outJsonCap: number): number;
}

interface EngineConfig {
  d_model: number;
  d_ff: number;
  n_layers: number;
  early_layer: number;
  vocab_size: number;
  max_seq_len: number;
  lora_rank: number;
  quant_mode: number;
}

interface DraftRequestBody {
  token_ids?: number[];
  prompt?: string;
  messages?: Array<{ role?: string; content?: unknown }>;
  model?: string;
  provider?: string;
  upstream_model?: string;
  thinking_mode?: string;
  reasoning_effort?: string;
  has_tools?: boolean;
  tools?: unknown[];
  tool_choice?: unknown;
  has_json_schema?: boolean;
  response_format?: unknown;
  temperature?: number;
  n_msgs?: number;
  last_role?: string | number;
  tau?: number;
}

const MAX_BODY_BYTES = 256 * 1024;
const MAX_WEIGHTS_BYTES = 32 * 1024 * 1024;
const SHARD_RE = /^[a-z0-9][a-z0-9_-]{0,31}$/;
const encoder = new TextEncoder();
const decoder = new TextDecoder();

function safeStr(v: unknown, fallback: string, maxLen = 128): string {
  if (typeof v !== "string") return fallback;
  const s = v.trim();
  return s ? s.slice(0, maxLen) : fallback;
}

function clipHeadTail(values: ArrayLike<number>, cap: number): Uint32Array {
  const n = values.length;
  if (n <= cap) {
    const out = new Uint32Array(n);
    for (let i = 0; i < n; i++) out[i] = values[i] >>> 0;
    return out;
  }
  const head = Math.floor(cap / 2);
  const tail = cap - head;
  const out = new Uint32Array(cap);
  for (let i = 0; i < head; i++) out[i] = values[i] >>> 0;
  for (let i = 0; i < tail; i++) out[head + i] = values[n - tail + i] >>> 0;
  return out;
}

function tokenizeInput(body: DraftRequestBody, maxToks: number): Uint32Array {
  const cap = Math.max(1, maxToks);
  if (Array.isArray(body.token_ids) && body.token_ids.length > 0) {
    const raw: number[] = [];
    for (const item of body.token_ids) {
      const n = Number(item);
      raw.push(Number.isFinite(n) && n >= 0 ? Math.trunc(n) : 0);
    }
    return clipHeadTail(raw, cap);
  }
  let text = typeof body.prompt === "string" ? body.prompt : "";
  if (!text && Array.isArray(body.messages)) {
    text = body.messages
      .map((m) => `${m?.role ?? "user"}:${typeof m?.content === "string" ? m.content : JSON.stringify(m?.content ?? "")}`)
      .join("\n");
  }
  const bytes = encoder.encode(text);
  if (bytes.length === 0) return new Uint32Array([1]);
  return clipHeadTail(bytes, cap);
}

function buildWasiImports(): WebAssembly.Imports {
  const noop = () => 0;
  return {
    env: {
      emscripten_notify_memory_growth: () => {},
    },
    wasi_snapshot_preview1: {
      fd_write: () => 0,
      fd_close: noop,
      fd_seek: noop,
      fd_read: noop,
      environ_sizes_get: noop,
      environ_get: noop,
      clock_time_get: noop,
      proc_exit: (code: number) => {
        throw new Error(`sparky.wasm proc_exit(${code})`);
      },
    },
  };
}

class SparkyWasmBridge {
  private readonly ex: SparkyWasmExports;
  public config: EngineConfig = {
    d_model: 128,
    d_ff: 256,
    n_layers: 4,
    early_layer: 1,
    vocab_size: 512,
    max_seq_len: 128,
    lora_rank: 8,
    quant_mode: 1,
  };

  constructor(instance: WebAssembly.Instance) {
    this.ex = instance.exports as unknown as SparkyWasmExports;
    if (typeof this.ex._initialize === "function") {
      this.ex._initialize();
    }
  }

  private allocOrThrow(bytes: number): number {
    const ptr = this.ex.sparky_wasm_alloc(bytes >>> 0);
    if (!ptr) throw new Error(`WASM OOM allocating ${bytes} bytes`);
    return ptr;
  }

  private writeCString(s: string): number {
    const bytes = encoder.encode(s);
    const ptr = this.allocOrThrow(bytes.length + 1);
    const view = new Uint8Array(this.ex.memory.buffer, ptr, bytes.length + 1);
    view.set(bytes);
    view[bytes.length] = 0;
    return ptr;
  }

  private writeU32Array(arr: Uint32Array): number {
    const ptr = this.allocOrThrow(Math.max(4, arr.byteLength));
    new Uint32Array(this.ex.memory.buffer, ptr, arr.length).set(arr);
    return ptr;
  }

  refreshConfig(): EngineConfig {
    const outCap = 512;
    const outPtr = this.allocOrThrow(outCap);
    try {
      const n = this.ex.sparky_wasm_get_config(outPtr, outCap);
      if (n > 0) {
        const raw = decoder.decode(new Uint8Array(this.ex.memory.buffer, outPtr, n));
        this.config = JSON.parse(raw) as EngineConfig;
      }
      return this.config;
    } finally {
      this.ex.sparky_wasm_free(outPtr);
    }
  }

  initCompact(seed = 42, quantMode = 1): void {
    const rc = this.ex.sparky_wasm_init_compact(seed >>> 0, quantMode >>> 0);
    if (rc !== 0) throw new Error(`sparky_wasm_init_compact failed (${rc})`);
    this.refreshConfig();
  }

  loadSpky(bytes: Uint8Array): boolean {
    const ptr = this.allocOrThrow(bytes.byteLength);
    try {
      new Uint8Array(this.ex.memory.buffer, ptr, bytes.byteLength).set(bytes);
      const ok = this.ex.sparky_wasm_load_spky(ptr, bytes.byteLength >>> 0) === 0;
      if (ok) this.refreshConfig();
      return ok;
    } finally {
      this.ex.sparky_wasm_free(ptr);
    }
  }

  draft(
    toks: Uint32Array,
    model: string,
    provider: string,
    upstreamModel: string,
    thinkingMode: string,
    hasTools: boolean,
    nMsgs: number,
    reqFlags: number,
    tauOverride: number,
  ): string {
    const outCap = 1024;
    let toksPtr = 0,
      mPtr = 0,
      pPtr = 0,
      uPtr = 0,
      tPtr = 0,
      outPtr = 0;
    try {
      toksPtr = this.writeU32Array(toks);
      mPtr = this.writeCString(model);
      pPtr = this.writeCString(provider);
      uPtr = this.writeCString(upstreamModel);
      tPtr = this.writeCString(thinkingMode);
      outPtr = this.allocOrThrow(outCap);
      const n = this.ex.sparky_wasm_draft_ex(
        toksPtr,
        toks.length >>> 0,
        mPtr,
        pPtr,
        uPtr,
        tPtr,
        hasTools ? 1 : 0,
        nMsgs >>> 0,
        reqFlags >>> 0,
        tauOverride,
        outPtr,
        outCap,
      );
      if (n < 0) throw new Error(`sparky_wasm_draft failed (${n})`);
      return decoder.decode(new Uint8Array(this.ex.memory.buffer, outPtr, n));
    } finally {
      if (toksPtr) this.ex.sparky_wasm_free(toksPtr);
      if (mPtr) this.ex.sparky_wasm_free(mPtr);
      if (pPtr) this.ex.sparky_wasm_free(pPtr);
      if (uPtr) this.ex.sparky_wasm_free(uPtr);
      if (tPtr) this.ex.sparky_wasm_free(tPtr);
      if (outPtr) this.ex.sparky_wasm_free(outPtr);
    }
  }

  stats(): string {
    const outCap = 512;
    const outPtr = this.allocOrThrow(outCap);
    try {
      const n = this.ex.sparky_wasm_stats(outPtr, outCap);
      if (n < 0) throw new Error(`sparky_wasm_stats failed (${n})`);
      return decoder.decode(new Uint8Array(this.ex.memory.buffer, outPtr, n));
    } finally {
      this.ex.sparky_wasm_free(outPtr);
    }
  }
}

function jsonResponse(body: string | object, status = 200): Response {
  const payload = typeof body === "string" ? body : JSON.stringify(body);
  return new Response(payload, {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

async function readJsonObject<T extends object>(request: Request): Promise<T | null> {
  const cl = request.headers.get("content-length");
  if (cl !== null && Number(cl) > MAX_BODY_BYTES) return null;
  const buf = await request.arrayBuffer();
  if (buf.byteLength > MAX_BODY_BYTES) return null;
  if (buf.byteLength === 0) return {} as T;
  try {
    const parsed: unknown = JSON.parse(decoder.decode(buf));
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    return parsed as T;
  } catch {
    return null;
  }
}

async function verifyBearerConstantTime(presented: string, expected: string): Promise<boolean> {
  const [h1, h2] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(presented)),
    crypto.subtle.digest("SHA-256", encoder.encode(`Bearer ${expected}`)),
  ]);
  const a = new Uint8Array(h1);
  const b = new Uint8Array(h2);
  let diff = a.length ^ b.length;
  for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
  return diff === 0;
}

export class SparkyEdgeDO implements DurableObject {
  private readonly env: Env;
  private bridge: SparkyWasmBridge | null = null;
  private initPromise: Promise<void> | null = null;
  private shardName = "deepseek-primary";

  constructor(_state: DurableObjectState, env: Env) {
    this.env = env;
  }

  private get checkpointKey(): string {
    const prefix = (this.env.SPARKY_CHECKPOINT_PREFIX || "deepseek").replace(/\/+$/, "");
    return `${prefix}/${this.shardName}/latest.spky`;
  }

  private async ensureReady(): Promise<SparkyWasmBridge> {
    if (this.bridge) return this.bridge;
    if (!this.initPromise) {
      this.initPromise = (async () => {
        const instance = await WebAssembly.instantiate(sparkyWasmModule, buildWasiImports());
        const b = new SparkyWasmBridge(instance);
        let loaded = false;
        if (this.env.SPARKY_WEIGHTS) {
          try {
            const obj = await this.env.SPARKY_WEIGHTS.get(this.checkpointKey);
            if (obj) {
              const buf = new Uint8Array(await obj.arrayBuffer());
              loaded = b.loadSpky(buf);
            }
          } catch {
            loaded = false;
          }
        }
        if (!loaded) {
          b.initCompact(42, 1); // Random compact model. It is not a DeepSeek checkpoint.
        }
        this.bridge = b;
      })().catch((err) => {
        this.initPromise = null;
        throw err;
      });
    }
    await this.initPromise;
    return this.bridge!;
  }

  async fetch(request: Request): Promise<Response> {
    const url = new URL(request.url);
    const hdrShard = request.headers.get("x-sparky-shard");
    if (hdrShard && SHARD_RE.test(hdrShard)) {
      this.shardName = hdrShard;
    }

    if (request.method === "GET" && url.pathname === "/livez") {
      return jsonResponse({ ok: true, runtime: "cloudflare-edge-wasm-inference" });
    }
    const b = await this.ensureReady();

    if (request.method === "GET" && url.pathname === "/readyz") {
      return jsonResponse({ ok: true, shard: this.shardName, config: b.config });
    }
    if (request.method === "GET" && url.pathname === "/stats") {
      return jsonResponse(b.stats());
    }

    if (request.method === "POST" && url.pathname === "/draft") {
      const body = await readJsonObject<DraftRequestBody>(request);
      if (!body) return jsonResponse({ error: "invalid_json_or_too_large" }, 400);

      const toks = tokenizeInput(body, b.config.max_seq_len);
      const tcStr = typeof body.tool_choice === "string" ? body.tool_choice.trim().toLowerCase() : "";
      const hasTools =
        tcStr === "none"
          ? false
          : Boolean(body.has_tools || (Array.isArray(body.tools) && body.tools.length > 0));
      const nMsgs = Array.isArray(body.messages)
        ? body.messages.length
        : typeof body.n_msgs === "number" && Number.isFinite(body.n_msgs) && body.n_msgs > 0
          ? Math.trunc(body.n_msgs)
          : 0;
      let roleCode = 0;
      if (Array.isArray(body.messages) && body.messages.length > 0) {
        const rl = String(body.messages[body.messages.length - 1]?.role ?? "").trim().toLowerCase();
        roleCode = rl === "user" ? 1 : rl.startsWith("tool") ? 2 : rl === "assistant" ? 3 : 0;
      } else if (typeof body.last_role === "number") {
        roleCode = body.last_role & 0x03;
      } else if (typeof body.last_role === "string") {
        const rl = body.last_role.trim().toLowerCase();
        roleCode = rl === "user" ? 1 : rl.startsWith("tool") ? 2 : rl === "assistant" ? 3 : 0;
      }
      const hasJsonSchema = Boolean(body.has_json_schema || body.response_format);
      const tempLe01 =
        typeof body.temperature === "number" && Number.isFinite(body.temperature) && body.temperature >= 0 && body.temperature <= 0.1;
      const forceTool =
        tcStr === "required" || (typeof body.tool_choice === "object" && body.tool_choice !== null && !Array.isArray(body.tool_choice));
      const reEff =
        typeof body.reasoning_effort === "string" &&
        ["low", "medium", "high"].includes(body.reasoning_effort.trim().toLowerCase());
      const reqFlags =
        (roleCode & 0x03) |
        (hasJsonSchema ? 0x04 : 0) |
        (tempLe01 ? 0x08 : 0) |
        (forceTool ? 0x10 : 0) |
        (reEff ? 0x20 : 0);
      const tau =
        typeof body.tau === "number" && Number.isFinite(body.tau) && body.tau >= 0 && body.tau <= 1
          ? body.tau
          : 0.0;
      const t0 = performance.now();
      const out = b.draft(
        toks,
        safeStr(body.model, "deepseek-chat"),
        safeStr(body.provider, "deepseek"),
        safeStr(body.upstream_model, ""),
        safeStr(body.thinking_mode, "auto", 32),
        hasTools,
        nMsgs,
        reqFlags,
        tau,
      );
      const edgeMs = Math.round((performance.now() - t0) * 1000) / 1000;
      const resp = jsonResponse(out);
      resp.headers.set("x-sparky-edge-ms", String(edgeMs));
      resp.headers.set("x-sparky-tokens", String(toks.length));
      return resp;
    }

    if (request.method === "POST" && url.pathname === "/weights") {
      const cl = request.headers.get("content-length");
      if (cl !== null && Number(cl) > MAX_WEIGHTS_BYTES) {
        return jsonResponse({ error: "weights_too_large" }, 413);
      }
      const buf = new Uint8Array(await request.arrayBuffer());
      if (buf.byteLength < 64 || buf.byteLength > MAX_WEIGHTS_BYTES) {
        return jsonResponse({ error: "invalid_weights_size" }, 400);
      }
      if (!b.loadSpky(buf)) {
        return jsonResponse({ error: "invalid_spky_checkpoint" }, 400);
      }
      if (this.env.SPARKY_WEIGHTS) {
        await this.env.SPARKY_WEIGHTS.put(this.checkpointKey, buf, {
          httpMetadata: { contentType: "application/octet-stream" },
        });
      }
      return jsonResponse({ ok: true, bytes: buf.byteLength, config: b.config });
    }

    return jsonResponse({ error: "not_found" }, 404);
  }
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const isHealth = request.method === "GET" && url.pathname === "/livez";
    const isMutating = request.method === "POST" && url.pathname === "/weights";

    if (!isHealth) {
      if (env.SPARKY_AUTH_TOKEN) {
        const auth = request.headers.get("authorization") || "";
        const valid = await verifyBearerConstantTime(auth, env.SPARKY_AUTH_TOKEN);
        if (!valid) return jsonResponse({ error: "unauthorized" }, 401);
      } else if (isMutating && env.SPARKY_ALLOW_UNAUTH !== "true") {
        return jsonResponse({ error: "auth_required_for_weights_upload" }, 401);
      }
    }

    const shard = (url.searchParams.get("shard") || "deepseek-primary").trim().toLowerCase();
    if (!SHARD_RE.test(shard)) {
      return jsonResponse({ error: "invalid_shard_name" }, 400);
    }
    if (env.SPARKY_ALLOWED_SHARDS) {
      const allowed = new Set(env.SPARKY_ALLOWED_SHARDS.split(",").map((s) => s.trim().toLowerCase()));
      if (!allowed.has(shard)) return jsonResponse({ error: "shard_not_allowed" }, 403);
    }

    const id = env.SPARKY_DO.idFromName(shard);
    const stub = env.SPARKY_DO.get(id);
    const fwdHeaders = new Headers(request.headers);
    fwdHeaders.set("x-sparky-shard", shard);
    return stub.fetch(new Request(request, { headers: fwdHeaders }));
  },
};
