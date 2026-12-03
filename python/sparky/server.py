"""
HTTP server for the Python engine (`POST /draft`, `POST /observe`, `/readyz`, `/livez`, `/stats`).

`POST /draft` takes an OpenAI chat-completions body. `POST /observe` appends one line to a
capped NDJSON log. The server reloads when `active_version.txt` changes.
"""

from __future__ import annotations

import argparse
import collections
import hmac
import json
import math
import os
import re
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

from .model import ShortCircuitTwoTapEngine
from .prompt import infer_has_tools, infer_thinking_mode, request_has_image, resolve_model_name

VERSION_RE = re.compile(r"^v[0-9]+$")


def parse_version_num(ver: str) -> int:
    s = (ver or "").strip().lstrip("vV")
    return int(s) if s.isdigit() else 0


def resolve_safe_version_dir(prod_dir: Path, ver: str) -> Path:
    if not VERSION_RE.fullmatch(ver):
        raise ValueError(f"Unsafe version identifier: {ver!r}")
    versions_root = (prod_dir / "versions").resolve()
    target = (versions_root / ver).resolve()
    if not target.is_relative_to(versions_root):
        raise ValueError(f"Path traversal blocked for version: {ver!r}")
    return target


class SparkyRuntime:
    def __init__(
        self,
        engine_id: str = "sparky-deepseek-v1",
        max_gpu_waiters: int = 8,
        obs_path: Optional[Path] = None,
        max_obs_bytes: int = 256 * 1024 * 1024,
        auth_token: Optional[str] = None,
    ) -> None:
        self.engine_id = engine_id
        self.max_gpu_waiters = max_gpu_waiters
        self.obs_path = obs_path
        self.max_obs_bytes = max_obs_bytes
        self.auth_token = auth_token or ""
        self.gpu_lock = threading.Lock()
        self.meta_lock = threading.Lock()
        self.obs_lock = threading.Lock()
        self.engine: Optional[ShortCircuitTwoTapEngine] = None

        self.ready = False
        self.active_version = ""
        self.reloads = 0
        self.http_waiters = 0
        self.http_draft_reqs = 0
        self.http_draft_emits = 0
        self.http_shed_reqs = 0
        self.http_early_exits = 0
        self.http_final_exits = 0
        self.obs_received = 0
        self.http_lat_ms: collections.deque[float] = collections.deque(maxlen=256)

    def load_checkpoint_dir(self, checkpoint_dir: Path, ver: str, device: str = "cuda") -> int:
        """Load a checkpoint safely and swap atomically so reload failure never breaks serving."""
        new_eng = ShortCircuitTwoTapEngine(checkpoint_dir, checkpoint_version=ver, device=device)
        with self.gpu_lock:
            old = self.engine
            self.engine = new_eng
            with self.meta_lock:
                self.active_version = ver
                self.ready = True
                self.reloads += 1
                reloads = self.reloads
        if old is not None:
            old.close()
        return reloads

    def load_version(self, prod_dir: Path, ver: str, device: str = "cuda") -> int:
        vdir = resolve_safe_version_dir(prod_dir, ver)
        return self.load_checkpoint_dir(vdir, ver, device=device)

    def record_observation(self, obs: Dict[str, Any]) -> bool:
        if self.obs_path is not None:
            self.obs_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(obs, ensure_ascii=False, separators=(",", ":")) + "\n"
            with self.obs_lock:
                if self.obs_path.exists() and self.obs_path.stat().st_size + len(line.encode("utf-8")) > self.max_obs_bytes:
                    return False
                with self.obs_path.open("a", encoding="utf-8") as f:
                    f.write(line)
        with self.meta_lock:
            self.obs_received += 1
        return True

    def get_readiness(self) -> tuple[bool, str]:
        with self.meta_lock:
            return self.ready, self.active_version

    def get_obs_received(self) -> int:
        with self.meta_lock:
            return self.obs_received

    def draft_http(
        self,
        msg: Dict[str, Any],
        tau_override: Optional[float] = None,
        block_prose_with_tools: bool = False,
        allow_reasoning_channel: bool = True,
    ) -> Dict[str, Any]:
        with self.meta_lock:
            if not self.ready:
                return {"ok": False, "engine_id": self.engine_id, "abstained_reason": "loading", "tokens": []}
            if self.http_waiters >= self.max_gpu_waiters:
                self.http_shed_reqs += 1
                ver = self.active_version
                vn = parse_version_num(ver)
                return {
                    "ok": True,
                    "engine_id": self.engine_id,
                    "checkpoint_version": ver,
                    "model_lora_version": vn,
                    "cont_lora_version": vn,
                    "effective_tau": 1.01,
                    "abstained_reason": "gpu_shed",
                    "p_tool": 0.0,
                    "p_reasoning": 0.0,
                    "gpu_ms": 0.0,
                    "tokens": [],
                }
            self.http_waiters += 1

        try:
            with self.gpu_lock:
                eng = self.engine
                if eng is None:
                    return {"ok": False, "engine_id": self.engine_id, "abstained_reason": "reloading", "tokens": []}
                ver = eng.checkpoint_version
                dec = eng.draft_one(
                    msg,
                    tau_override=tau_override,
                    block_prose_with_tools=block_prose_with_tools,
                )
        finally:
            with self.meta_lock:
                self.http_waiters -= 1

        gpu_ms = round(dec.draft_us / 1000.0, 3)
        vn = parse_version_num(ver)
        tokens = []
        abstain_reason = dec.abstained_reason

        if dec.emitted:
            if dec.emit_channel == "content" or (allow_reasoning_channel and dec.emit_channel == "reasoning"):
                tokens = [
                    {
                        "text": dec.pred_str,
                        "token_id": int(dec.token_id),
                        "channel": dec.emit_channel,
                        "p_pref": round(float(dec.score), 5),
                        "chain_p": round(float(dec.score), 5),
                        "schedule_ms": round(gpu_ms, 2),
                    }
                ]
                abstain_reason = ""
            else:
                abstain_reason = "reasoning_channel_disabled"

        with self.meta_lock:
            self.http_draft_reqs += 1
            if tokens:
                self.http_draft_emits += 1
            early_exit = (eng.early_layer + 1) if eng is not None else -1
            final_exit = eng.n_layers if eng is not None else -1
            if dec.exit_layer == early_exit:
                self.http_early_exits += 1
            elif dec.exit_layer == final_exit and final_exit != early_exit:
                self.http_final_exits += 1
            if gpu_ms > 0:
                self.http_lat_ms.append(gpu_ms)

        return {
            "ok": True,
            "engine_id": self.engine_id,
            "checkpoint_version": ver,
            "model_lora_version": vn,
            "cont_lora_version": vn,
            "effective_tau": round(float(dec.effective_tau), 4),
            "abstained_reason": abstain_reason,
            "p_tool": round(float(dec.p_tool), 5),
            "p_reasoning": round(float(dec.p_reasoning), 5),
            "gpu_ms": gpu_ms,
            "tokens": tokens,
        }

    def snapshot(self) -> Dict[str, Any]:
        with self.meta_lock:
            lats = sorted(self.http_lat_ms)
            p50 = round(lats[len(lats) // 2], 2) if lats else 0.0
            return {
                "ok": self.ready,
                "engine_id": self.engine_id,
                "active_version": self.active_version,
                "reloads": self.reloads,
                "http_draft_reqs": self.http_draft_reqs,
                "http_draft_emits": self.http_draft_emits,
                "http_shed_reqs": self.http_shed_reqs,
                "early_exits": self.http_early_exits,
                "final_exits": self.http_final_exits,
                "http_p50_ms": p50,
                "obs_received": self.obs_received,
            }


def _hdr_get(headers, *keys: str) -> str:
    for k in keys:
        v = headers.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def _hdr_bool(headers, *keys: str) -> bool:
    return _hdr_get(headers, *keys).lower() in ("1", "true", "yes")


def _hdr_float(headers, *keys: str) -> Optional[float]:
    raw = _hdr_get(headers, *keys)
    if not raw:
        return None
    try:
        v = float(raw)
        if math.isfinite(v) and 0.0 <= v <= 1.0:
            return v
    except ValueError:
        pass
    return None


def start_server(port: int, rt: SparkyRuntime, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            super().setup()
            self.request.settimeout(5.0)
            self.close_connection = True

        def _check_auth(self) -> bool:
            if not rt.auth_token:
                return True
            auth = self.headers.get("Authorization") or ""
            return hmac.compare_digest(auth, f"Bearer {rt.auth_token}")

        def _json(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/livez":
                self._json(200, {"ok": True})
            elif path == "/readyz":
                ready, ver = rt.get_readiness()
                self._json(200 if ready else 503, {"ready": ready, "version": ver})
            elif path == "/stats":
                if not self._check_auth():
                    self._json(401, {"ok": False, "error": "unauthorized"})
                    return
                self._json(200, rt.snapshot())
            else:
                self._json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._check_auth():
                self._json(401, {"ok": False, "error": "unauthorized"})
                return
            # Reject request-smuggling headers (Transfer-Encoding / duplicate Content-Length)
            if self.headers.get_all("Transfer-Encoding"):
                self._json(501, {"ok": False, "error": "transfer_encoding_unsupported"})
                return
            cl_vals = self.headers.get_all("Content-Length") or []
            if len(cl_vals) != 1 or not cl_vals[0].strip().isdigit():
                self._json(400, {"ok": False, "abstained_reason": "invalid_content_length", "tokens": []})
                return
            clen = int(cl_vals[0].strip())
            if clen <= 0 or clen > 4 * 1024 * 1024:
                self._json(400, {"ok": False, "abstained_reason": "invalid_content_length", "tokens": []})
                return
            try:
                raw = self.rfile.read(clen)
                if len(raw) != clen:
                    raise ValueError("truncated body")
                body = json.loads(raw.decode("utf-8", errors="replace"))
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except Exception:
                self._json(400, {"ok": False, "abstained_reason": "invalid_json", "tokens": []})
                return

            if path == "/observe":
                if not rt.record_observation(body):
                    self._json(507, {"ok": False, "error": "obs_log_cap_reached"})
                    return
                self._json(202, {"ok": True, "obs_received": rt.get_obs_received()})
                return
            if path != "/draft":
                self._json(404, {"error": "not_found"})
                return

            hdr_model = _hdr_get(self.headers, "X-Sparky-Model", "X-LP-Model")
            body_provider = body.get("provider") if isinstance(body.get("provider"), str) else ""
            body_upstream = body.get("upstream_model") if isinstance(body.get("upstream_model"), str) else ""
            msg: Dict[str, Any] = {
                "request_id": _hdr_get(self.headers, "X-Sparky-Request-Id", "X-LP-Request-Id"),
                "model_resolved": hdr_model or resolve_model_name({}, body),
                "provider": _hdr_get(self.headers, "X-Sparky-Provider", "X-LP-Provider") or body_provider.strip() or "deepseek",
                "upstream_model": _hdr_get(self.headers, "X-Sparky-Upstream-Model", "X-LP-Upstream-Model") or body_upstream.strip(),
                "thinking_mode": _hdr_get(self.headers, "X-Sparky-Thinking-Mode", "X-LP-Thinking-Mode") or infer_thinking_mode({}, body),
                "has_tools": _hdr_bool(self.headers, "X-Sparky-Has-Tools", "X-LP-Has-Tools") or bool(infer_has_tools({}, body)),
                "has_image": _hdr_bool(self.headers, "X-Sparky-Has-Image", "X-LP-Has-Image") or request_has_image(body),
                "has_json_schema": bool(body.get("response_format")),
                "request_json": body,
            }
            resp = rt.draft_http(
                msg,
                tau_override=_hdr_float(self.headers, "X-Sparky-Tau", "X-LP-Tau"),
                block_prose_with_tools=_hdr_bool(self.headers, "X-Sparky-Block-Prose-Tools", "X-LP-Block-Prose-Tools"),
                allow_reasoning_channel=_hdr_get(self.headers, "X-Sparky-Allow-Reasoning", "X-LP-Allow-Reasoning").lower() not in ("0", "false", "no"),
            )
            self._json(200 if resp.get("ok") else 503, resp)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main() -> None:
    ap = argparse.ArgumentParser(description="Sparky Python HTTP server")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--prod-dir", help="Production dir with active_version.txt & versions/vN/ (hot-reloading)")
    grp.add_argument("--checkpoint", help="Single checkpoint dir containing merged_lm/, twotap_3ch_heads.pt, calibrator.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--engine-id", default="sparky-deepseek-v1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-gpu-waiters", type=int, default=8)
    ap.add_argument("--obs-file", default="")
    ap.add_argument("--auth-token", default=os.environ.get("SPARKY_AUTH_TOKEN", ""))
    args = ap.parse_args()

    rt = SparkyRuntime(
        engine_id=args.engine_id,
        max_gpu_waiters=args.max_gpu_waiters,
        obs_path=Path(args.obs_file) if args.obs_file else None,
        auth_token=args.auth_token,
    )
    if args.checkpoint:
        rt.load_checkpoint_dir(Path(args.checkpoint), ver="v1", device=args.device)

    srv = start_server(args.port, rt, host=args.host)
    stop = False

    def _sig(_s, _f):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    prod_dir = Path(args.prod_dir) if args.prod_dir else None
    try:
        while not stop:
            if prod_dir is not None:
                av = prod_dir / "active_version.txt"
                if av.exists():
                    try:
                        ver = av.read_text(encoding="utf-8").strip()
                        _, cur_ver = rt.get_readiness()
                        if ver and ver != cur_ver:
                            rt.load_version(prod_dir, ver, device=args.device)
                    except Exception as exc:
                        print(f"[sparky] hot-reload failed (keeping previous engine): {exc}", file=sys.stderr)
            time.sleep(5.0)
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
