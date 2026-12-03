"""
One logistic head per channel, then a threshold per (model, provider, thinking mode).

The 13 features are listed in the repository README. Model, provider, and thinking mode pick the threshold. They are not features.
"""

from __future__ import annotations

import collections
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .prompt import is_ambiguous_provider

EDGE_HEADS = (
    "content_early",
    "reason_early",
    "content_final",
    "reason_final",
    "tool_abstain_early",
)


def bucket_key(model: str, provider: str, thinking_mode: str) -> str:
    return f"{model}|{provider}|{thinking_mode}"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def edge_features(
    rt: np.ndarray,
    p1: float,
    margin: float,
    has_tools: int,
    item: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """The 13 numbers `make_platt_features` builds in the C engine."""
    p1c = float(p1) if math.isfinite(float(p1)) else 0.0
    p1c = min(max(p1c, 1e-6), 1.0 - 1e-6)
    margin_f = float(margin) if math.isfinite(float(margin)) else 0.0
    rt_f = [float(rt[i]) if math.isfinite(float(rt[i])) else 0.0 for i in range(3)]
    nm = int(item.get("n_msgs") or 0) if isinstance(item, dict) else 0
    lr = int(item.get("last_role") or 0) if isinstance(item, dict) else 0
    js = 1.0 if (isinstance(item, dict) and item.get("has_json_schema")) else 0.0
    tl = 1.0 if (isinstance(item, dict) and item.get("temp_le_01")) else 0.0
    nm_c = min(max(nm, 0), 4096)
    turn1 = 1.0 if (0 < nm_c <= 2 and lr == 1) else 0.0
    log_msgs = math.log(1.0 + float(nm_c)) if nm_c > 0 else 0.0
    last_u = 1.0 if lr == 1 else 0.0
    last_t = 1.0 if lr == 2 else 0.0
    return np.asarray(
        rt_f + [math.log(p1c), math.log(1.0 - p1c), margin_f, float(has_tools), turn1, log_msgs, last_u, last_t, js, tl],
        dtype=np.float32,
    )


def features_batch(feat: Dict[str, Any], items: List[Dict[str, Any]], tap: str) -> np.ndarray:
    rt = feat[f"{tap}_rt"]
    p1 = feat[f"{tap}_p1"]
    mg = feat[f"{tap}_mg"]
    return np.stack(
        [edge_features(rt[i], float(p1[i]), float(mg[i]), int(items[i]["has_tools"]), items[i]) for i in range(len(items))],
        axis=0,
    )


def _fit_logreg_oof(X: np.ndarray, y: np.ndarray, C: float = 0.5) -> Tuple[Optional[Dict[str, Any]], np.ndarray]:
    n = len(y)
    pos = int(y.sum()) if n else 0
    neg = n - pos
    if n < 20 or pos < 5 or neg < 5:
        return None, np.zeros(n, dtype=np.float32)

    n_splits = min(5, pos, neg)
    oof = np.zeros(n, dtype=np.float32)
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        for tr, va in skf.split(X, y):
            clf = LogisticRegression(C=C, max_iter=500).fit(X[tr], y[tr])
            oof[va] = clf.predict_proba(X[va])[:, 1]
    else:
        clf = LogisticRegression(C=C, max_iter=500).fit(X, y)
        oof = clf.predict_proba(X)[:, 1]

    full = LogisticRegression(C=C, max_iter=500).fit(X, y)
    weights = {
        "coef": [float(v) for v in full.coef_[0]],
        "intercept": float(full.intercept_[0]),
    }
    return weights, oof


def _select_bucket_thresholds_oof(
    probs: np.ndarray,
    y_true: np.ndarray,
    items_subset: List[Dict[str, Any]],
    target_acc: float = 0.995,
    floor_tau: float = 0.88,
    min_clean_emits: int = 6,
    min_emits_general: int = 15,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    by_b: Dict[str, List[int]] = collections.defaultdict(list)
    for idx, it in enumerate(items_subset):
        bk = bucket_key(
            str(it.get("model") or "unknown"),
            str(it.get("provider") or "unknown"),
            str(it.get("thinking_mode") or "auto"),
        )
        by_b[bk].append(idx)

    cands = [
        0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.93, 0.94, 0.95,
        0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.992, 0.995, 0.997, 0.999,
    ]
    b_taus: Dict[str, float] = {}
    b_meta: Dict[str, Any] = {}
    tot_em, tot_ok = 0, 0

    for bk, idxs in sorted(by_b.items()):
        prov_part = bk.split("|", 2)[1] if "|" in bk else ""
        if is_ambiguous_provider(prov_part) or len(idxs) < min_clean_emits:
            continue
        p_b = probs[idxs]
        y_b = y_true[idxs]
        chosen_tau = 1.01
        chosen_em, chosen_ok = 0, 0
        for tau in cands:
            if tau < floor_tau:
                continue
            mask = p_b >= tau
            em = int(mask.sum())
            if em < min_clean_emits:
                continue
            ok = int(y_b[mask].sum())
            acc = ok / em
            if (em < min_emits_general and ok == em) or (em >= min_emits_general and acc >= target_acc):
                chosen_tau = tau
                chosen_em, chosen_ok = em, ok
                break
        if chosen_tau <= 1.0:
            b_taus[bk] = chosen_tau
            b_meta[bk] = {
                "tau": chosen_tau,
                "emits": chosen_em,
                "ok": chosen_ok,
                "acc": round(100.0 * chosen_ok / chosen_em, 2),
            }
            tot_em += chosen_em
            tot_ok += chosen_ok

    return b_taus, {
        "active_buckets": len(b_taus),
        "emits": tot_em,
        "ok": tot_ok,
        "acc": round(100.0 * tot_ok / tot_em, 2) if tot_em else 0.0,
        "buckets": b_meta,
    }


def _select_abstain_threshold_oof(
    probs_tool: np.ndarray,
    is_emit_true: np.ndarray,
    is_tool_true: np.ndarray,
    max_emit_loss: float = 0.005,
    min_tool_cut: int = 3,
) -> Tuple[float, Dict[str, Any]]:
    tot_emit = int(is_emit_true.sum())
    tot_tool = int(is_tool_true.sum())
    if tot_tool < 10 or len(probs_tool) == 0 or float(np.max(probs_tool)) <= 0.0:
        return 1.01, {"tool_cut": 0, "tool_total": tot_tool, "emit_lost": 0, "emit_total": tot_emit}
    for tau in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.985, 0.995]:
        mask = probs_tool >= tau
        lost = int(is_emit_true[mask].sum())
        cut = int(is_tool_true[mask].sum())
        loss_rate = (lost / tot_emit) if tot_emit > 0 else 0.0
        if cut >= min_tool_cut and loss_rate <= max_emit_loss:
            return tau, {
                "tool_cut": cut,
                "tool_total": tot_tool,
                "tool_cut_pct": round(100.0 * cut / tot_tool, 1),
                "emit_lost": lost,
                "emit_total": tot_emit,
            }
    return 1.01, {"tool_cut": 0, "tool_total": tot_tool, "emit_lost": 0, "emit_total": tot_emit}


def _normalize_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """Accept a version-3 state, an older file with `edge_platt`, or a bare edge dict."""
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported calibrator object: {type(state).__name__}")

    if isinstance(state.get("edge_platt"), dict):
        src = state["edge_platt"]
        heads_in = {name: src.get(name) for name in EDGE_HEADS}
        buckets = dict(src.get("buckets") or {})
        tau_tool = float(src.get("tau_tool_abstain_early", 1.01))
        models = list(state.get("models") or [])
        oof = dict(state.get("oof_summary") or {})
        extra = state
    elif isinstance(state.get("heads"), dict) and "content_early" in state["heads"]:
        heads_in = {name: state["heads"].get(name) for name in EDGE_HEADS}
        buckets = dict(state.get("buckets") or {})
        tau_tool = float(state.get("tau_tool_abstain_early", 1.01))
        models = list(state.get("models") or [])
        oof = dict(state.get("oof_summary") or {})
        extra = state
    elif "content_early" in state or "tau_tool_abstain_early" in state:
        heads_in = {name: state.get(name) for name in EDGE_HEADS}
        buckets = dict(state.get("buckets") or {})
        tau_tool = float(state.get("tau_tool_abstain_early", 1.01))
        models = list(state.get("models") or [])
        oof = {}
        extra = state
    else:
        raise ValueError("Calibrator has no 13-feature heads. Refit it before serving or exporting.")

    return {
        "version": 3,
        "fitted_at_unix": extra.get("fitted_at_unix"),
        "cal_rows": extra.get("cal_rows"),
        "target_acc": extra.get("target_acc"),
        "models": models,
        "heads": heads_in,
        "buckets": buckets,
        "tau_tool_abstain_early": tau_tool,
        "oof_summary": oof,
    }


class ProviderPlattCalibrator:
    """Logistic heads and one threshold per (model, provider, thinking mode)."""

    def __init__(self, state: Dict[str, Any]):
        self.state = _normalize_state(state)
        self.models: List[str] = list(self.state["models"])
        self.known_models = set(self.models)
        self.heads: Dict[str, Optional[Dict[str, Any]]] = self.state["heads"]
        self.buckets: Dict[str, Dict[str, Any]] = self.state["buckets"]
        self.tau_tool_abstain_early = float(self.state["tau_tool_abstain_early"])
        self.oof_summary: Dict[str, Any] = self.state["oof_summary"]

    def features_for_serving(
        self,
        rt,
        p1,
        margin,
        has_tools,
        provider,
        thinking_mode,
        model,
        item: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        # provider, thinking_mode, and model select the threshold bucket. They are not features.
        del provider, thinking_mode, model
        return edge_features(rt, p1, margin, has_tools, item)

    def features_for_serving_batch(self, feat: Dict[str, Any], items: List[Dict[str, Any]], tap: str) -> np.ndarray:
        return features_batch(feat, items, tap)

    def score_serving(self, head_name: str, x: np.ndarray) -> float:
        h = self.heads.get(head_name)
        if not h:
            return 0.0
        coef = np.asarray(h["coef"], dtype=np.float32)
        z = float(np.dot(x, coef) + float(h["intercept"]))
        return float(_sigmoid(np.asarray([z], dtype=np.float32))[0])

    def score_serving_batch(self, head_name: str, X: np.ndarray) -> np.ndarray:
        h = self.heads.get(head_name)
        if not h or len(X) == 0:
            return np.zeros(len(X), dtype=np.float32)
        coef = np.asarray(h["coef"], dtype=np.float32)
        return _sigmoid(X @ coef + float(h["intercept"])).astype(np.float32)

    def serving_threshold(self, head_name: str, model: str, provider: str, thinking_mode: str) -> float:
        if is_ambiguous_provider(provider):
            return 1.01
        if head_name == "tool_abstain_early":
            return self.tau_tool_abstain_early
        key = {
            "content_early": "tau_content_early",
            "reason_early": "tau_reason_early",
            "content_final": "tau_content_final",
            "reason_final": "tau_reason_final",
        }[head_name]
        bucket = self.buckets.get(bucket_key(model, provider, thinking_mode))
        if not bucket:
            return 1.01
        return float(bucket.get(key, 1.01))

    def to_edge_calibrator_dict(self) -> Dict[str, Any]:
        """Dict written into `.spky` by `encode_binary_calibrator`."""
        out: Dict[str, Any] = {name: self.heads.get(name) for name in EDGE_HEADS}
        out["tau_tool_abstain_early"] = self.tau_tool_abstain_early
        out["buckets"] = self.buckets
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(self.state, indent=2))
                f.flush()
                os.fsync(f.fileno())
            tmp_path.replace(path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> "ProviderPlattCalibrator":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def fit(
        cls,
        cal_items: List[Dict[str, Any]],
        cal_feat: Dict[str, Any],
        target_acc: float = 0.995,
        min_model_rows: int = 15,
        prior_items: Optional[List[Dict[str, Any]]] = None,
        floor_tau_early: float = 0.93,
        floor_tau_final: float = 0.88,
    ) -> "ProviderPlattCalibrator":
        nonstationary_buckets = set()
        if prior_items:
            pr_tot = collections.Counter(
                bucket_key(str(x.get("model") or "unknown"), str(x.get("provider") or "unknown"), str(x.get("thinking_mode") or "auto"))
                for x in prior_items
            )
            pr_rea = collections.Counter(
                bucket_key(str(x.get("model") or "unknown"), str(x.get("provider") or "unknown"), str(x.get("thinking_mode") or "auto"))
                for x in prior_items
                if int(x.get("route_y", 0)) == 1
            )
            ca_tot = collections.Counter(
                bucket_key(str(x.get("model") or "unknown"), str(x.get("provider") or "unknown"), str(x.get("thinking_mode") or "auto"))
                for x in cal_items
            )
            ca_rea = collections.Counter(
                bucket_key(str(x.get("model") or "unknown"), str(x.get("provider") or "unknown"), str(x.get("thinking_mode") or "auto"))
                for x in cal_items
                if int(x.get("route_y", 0)) == 1
            )
            for bk, nc in ca_tot.items():
                np_b = pr_tot.get(bk, 0)
                if np_b >= 50 and nc >= 10:
                    if (pr_rea[bk] / np_b) >= 0.10 and (ca_rea[bk] / nc) < 0.02:
                        nonstationary_buckets.add(bk)

        model_cnt = collections.Counter(str(it.get("model") or "unknown") for it in cal_items)
        models = sorted(m for m, c in model_cnt.items() if c >= min_model_rows)
        if not models:
            models = sorted(model_cnt.keys())

        Xe = features_batch(cal_feat, cal_items, "e")
        Xd = features_batch(cal_feat, cal_items, "d")
        route_y = np.array([int(it["route_y"]) for it in cal_items], dtype=np.int64)
        ht = np.array([int(it["has_tools"]) for it in cal_items], dtype=np.int64)
        clean_mask = np.array(
            [not is_ambiguous_provider(str(it.get("provider") or "unknown")) for it in cal_items],
            dtype=np.bool_,
        )
        e_m = np.asarray(cal_feat["e_m"], dtype=np.bool_)
        d_m = np.asarray(cal_feat["d_m"], dtype=np.bool_)
        y_c_e = ((route_y == 0) & e_m).astype(np.int64)
        y_r_e = ((route_y == 1) & e_m).astype(np.int64)
        y_t = (route_y == 2).astype(np.int64)
        y_c_d = ((route_y == 0) & d_m).astype(np.int64)
        y_r_d = ((route_y == 1) & d_m).astype(np.int64)

        def _channel(X, y, mask, target, floor):
            sub = [it for it, keep in zip(cal_items, mask) if keep]
            weights, oof = _fit_logreg_oof(X[mask], y[mask])
            taus, meta = _select_bucket_thresholds_oof(oof, y[mask], sub, target_acc=target, floor_tau=floor)
            return weights, taus, meta

        nt_mask = (ht == 0) & clean_mask
        t_mask = (ht == 1) & clean_mask
        w_ce, bt_ce, meta_ce = _channel(Xe, y_c_e, nt_mask, target_acc, floor_tau_early)
        w_re, bt_re, meta_re = _channel(Xe, y_r_e, nt_mask, target_acc, floor_tau_early)
        w_te, oof_te = _fit_logreg_oof(Xe[t_mask], y_t[t_mask])
        tau_te, meta_te = _select_abstain_threshold_oof(
            oof_te,
            is_emit_true=((route_y[t_mask] == 0) | (route_y[t_mask] == 1)),
            is_tool_true=(route_y[t_mask] == 2),
            max_emit_loss=0.005,
        )
        w_cd, bt_cd, meta_cd = _channel(Xd, y_c_d, clean_mask, target_acc, floor_tau_final)
        w_rd, bt_rd, meta_rd = _channel(Xd, y_r_d, clean_mask, target_acc, floor_tau_final)

        buckets: Dict[str, Dict[str, Any]] = {}
        for bk in sorted(set(bt_ce) | set(bt_re) | set(bt_cd) | set(bt_rd)):
            if bk in nonstationary_buckets:
                continue
            bmeta = (meta_cd.get("buckets") or {}).get(bk) or (meta_ce.get("buckets") or {}).get(bk) or {}
            buckets[bk] = {
                "tau_content_early": float(bt_ce.get(bk, 1.01)),
                "tau_reason_early": float(bt_re.get(bk, 1.01)),
                "tau_content_final": float(bt_cd.get(bk, 1.01)),
                "tau_reason_final": float(bt_rd.get(bk, 1.01)),
                "cal_emits": int(bmeta.get("emits", 0)),
                "cal_ok": int(bmeta.get("ok", 0)),
            }

        return cls(
            {
                "version": 3,
                "fitted_at_unix": int(time.time()),
                "cal_rows": len(cal_items),
                "target_acc": target_acc,
                "models": models,
                "heads": {
                    "content_early": w_ce,
                    "reason_early": w_re,
                    "content_final": w_cd,
                    "reason_final": w_rd,
                    "tool_abstain_early": w_te,
                },
                "tau_tool_abstain_early": float(tau_te),
                "buckets": buckets,
                "oof_summary": {
                    "content_early": meta_ce,
                    "reason_early": meta_re,
                    "tool_abstain_early": meta_te,
                    "content_final": meta_cd,
                    "reason_final": meta_rd,
                },
            }
        )
