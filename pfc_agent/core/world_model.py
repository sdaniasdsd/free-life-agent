"""OpenSkydive Safety Gate + Dry-Run Engine + Stratified Online PyTorch World Model.

Key engineering safeguards:
  - Recursive JSON Schema x Code Path safety check (supports Python & JS access styles).
  - Strictly causal prequential online evaluation (predict BEFORE learning, zero open-book leakage).
  - Stratified Fail/OK replay buffers + mini-batch SGD (prevents failure drowning & buffer overfitting).
"""
import hashlib
import json
import math
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sandbox import ActionSandbox, dump

RE_MUTATE = re.compile(
    r"(world|w)\s*(?:\.|\[)(?:['\"]?[\w$]+['\"]?)\]?\s*(?:=(?!=)|\+=|\.append\s*\(|\.push\s*\(|\.update\s*\(|\.setdefault\s*\()"
)
RE_JS_CHAIN = re.compile(r"(?<![\w.$])(?:world|w)((?:\.[A-Za-z_$][\w$]*){1,4})")
RE_PY_CHAIN = re.compile(r"(?<![\w.])(?:world|w)((?:\[['\"][^'\"]+['\"]\]){1,4})")
RE_FORBIDDEN = re.compile(r"\b(import\s+os|import\s+sys|open\s*\(|__import__|eval\s*\(|exec\s*\(|console\.|require\s*\(|process\.|fetch\s*\()")
RE_ASSIGN = re.compile(r"[.\w$\]]\s*(?:=(?!=)|\+=|-=)")
RE_CALL = re.compile(r"\w+\s*\(")
RE_TOKENS = re.compile(r"[A-Za-z_$][\w$]*|[{}()\[\];.=+-]+")

HASH_DIM = 64
STRUCT_DIM = 14
FEAT_DIM = STRUCT_DIM + HASH_DIM  # 78


def collect_world_paths(obj: Any, prefix: str = "", depth: int = 0, max_depth: int = 4) -> set:
    paths = set()
    if depth >= max_depth or not isinstance(obj, dict):
        return paths
    for k, v in obj.items():
        p = f"{prefix}.{k}" if prefix else str(k)
        paths.add(p)
        if isinstance(v, dict):
            paths.update(collect_world_paths(v, p, depth + 1, max_depth))
    return paths


def static_safety_check(world_obj: Dict[str, Any], code: str) -> dict:
    """Deterministic OpenSkydive local safety validator with recursive schema check."""
    c = (code or "").strip()
    if not c:
        return dict(safe=True, risk=0.0, reasons=[], missing_paths=[])

    existing = collect_world_paths(world_obj if isinstance(world_obj, dict) else {})
    reasons: List[str] = []
    missing_paths: List[str] = []
    risk = 0.0

    if RE_FORBIDDEN.search(c):
        reasons.append("forbidden_host_api")
        risk += 0.70

    if c.count("{") != c.count("}") or c.count("(") != c.count(")") or c.count("[") != c.count("]"):
        reasons.append("bracket_mismatch")
        risk += 0.85

    # Check both JS (world.a.b) and Python (world["a"]["b"]) nested accesses
    chains: List[List[str]] = []
    for m in RE_JS_CHAIN.findall(c):
        parts = [p for p in m.split(".") if p]
        if len(parts) >= 2:
            chains.append(parts)
    for m in RE_PY_CHAIN.findall(c):
        parts = re.findall(r"\['([^']+)'\]|\[\"([^\"]+)\"\]", m)
        flat = [a or b for a, b in parts]
        if len(flat) >= 2:
            chains.append(flat)

    for parts in chains:
        for depth in range(1, len(parts)):
            parent = ".".join(parts[:depth])
            if parent not in existing:
                if f"setdefault('{parts[0]}'" not in c and f'setdefault("{parts[0]}"' not in c and f"if '{parts[0]}' not in" not in c and f'if "{parts[0]}" not in' not in c and f"!world.{parent}" not in c:
                    full = ".".join(parts)
                    if full not in missing_paths:
                        missing_paths.append(full)
                    break

    if missing_paths:
        reasons.append(f"missing_schema_parent:{missing_paths[0]}")
        risk += min(0.75, 0.45 + 0.15 * len(missing_paths))

    risk = min(1.0, round(risk, 4))
    return dict(safe=(risk < 0.45), risk=risk, reasons=reasons, missing_paths=missing_paths[:5])


def extract_features(world_obj: Dict[str, Any], code: str, intent: str, simulate: bool) -> Tuple[np.ndarray, dict]:
    c = code or ""
    gate = static_safety_check(world_obj, c)
    w_size = len(dump(world_obj).encode("utf8")) if isinstance(world_obj, dict) else 0
    n_keys = len(world_obj) if isinstance(world_obj, dict) else 0
    mut = 1.0 if RE_MUTATE.search(c) else 0.0

    struct = np.array([
        math.log1p(len(c)),
        math.log1p(c.count("\n") + 1),
        float(len(RE_ASSIGN.findall(c))),
        float(len(RE_CALL.findall(c))),
        float(bool(simulate)),
        mut,
        float(gate["risk"]),
        float(len(gate["missing_paths"])),
        1.0 if "try" in c else 0.0,
        1.0 if "reading" in c else 0.0,
        math.log1p(w_size),
        math.log1p(n_keys),
        float(bool(c.strip())),
        math.log1p(len(intent or "")),
    ], dtype=np.float32)

    hvec = np.zeros(HASH_DIM, dtype=np.float32)
    for tok in RE_TOKENS.findall((intent or "") + " " + c)[:256]:
        hv = int(hashlib.blake2b(tok.encode("utf8"), digest_size=4).hexdigest(), 16)
        hvec[hv % HASH_DIM] += 1.0 if (hv & 1) else -1.0
    n = float(np.linalg.norm(hvec))
    if n > 1e-6:
        hvec /= n

    return np.concatenate([struct, hvec], axis=0), gate


def compute_auroc(y_true, y_score) -> Optional[float]:
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    pos, neg = y_true == 1, y_true == 0
    np_, nn_ = int(pos.sum()), int(neg.sum())
    if np_ == 0 or nn_ == 0:
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    s = y_score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    u = ranks[pos].sum() - np_ * (np_ + 1) / 2.0
    return round(float(u / (np_ * nn_)), 4)


class OnlineWorldNet(nn.Module):
    def __init__(self, d_in: int = FEAT_DIM, h: int = 96):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(d_in, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(h, h // 2),
            nn.LayerNorm(h // 2),
            nn.SiLU(),
        )
        self.head_fail = nn.Linear(h // 2, 1)
        self.head_chg = nn.Linear(h // 2, 1)
        self.head_dl = nn.Linear(h // 2, 1)

    def forward(self, x):
        z = self.trunk(x)
        return (
            self.head_fail(z).squeeze(-1),
            self.head_chg(z).squeeze(-1),
            self.head_dl(z).squeeze(-1),
        )


class OnlineWorldTrainer:
    """Strictly causal online PyTorch world model with stratified fail/ok buffers."""

    def __init__(self, log_path: Path, cfg: dict | None = None):
        tcfg = (cfg or {}).get("training") or {}
        seed = int(tcfg.get("seed", 42))
        self._lock = threading.Lock()
        self.log_path = log_path
        self.fail_cap = int(tcfg.get("fail_buffer_cap", 512))
        self.ok_cap = int(tcfg.get("ok_buffer_cap", 1024))
        self.batch_size = int(tcfg.get("batch_size", 64))

        torch.manual_seed(seed)
        self._rng = np.random.default_rng(seed)
        self.model = OnlineWorldNet(FEAT_DIM, h=int(tcfg.get("hidden_dim", 96)))
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(tcfg.get("lr", 3e-3)),
            weight_decay=float(tcfg.get("weight_decay", 0.02)),
        )

        self.fail_buffer: list = []
        self.ok_buffer: list = []
        self._n_stat = 0
        self._mean = np.zeros(FEAT_DIM, dtype=np.float64)
        self._m2 = np.zeros(FEAT_DIM, dtype=np.float64)

        self.preq_fail_y = deque(maxlen=60)
        self.preq_fail_p = deque(maxlen=60)
        self.preq_chg_y = deque(maxlen=60)
        self.preq_chg_p = deque(maxlen=60)

        self.step_count = 0
        self.n_factual = 0
        self.n_cf = 0
        self.gate_blocks = 0
        self.metrics_history: List[dict] = []

    def _norm(self, x_np: np.ndarray) -> torch.Tensor:
        if self._n_stat < 2:
            return torch.tensor(x_np, dtype=torch.float32)
        sd = np.sqrt(np.maximum(self._m2 / max(1, self._n_stat - 1), 1e-4))
        z = np.clip((x_np - self._mean) / sd, -8.0, 8.0)
        return torch.tensor(z, dtype=torch.float32)

    def _update_stats(self, x_np: np.ndarray):
        self._n_stat += 1
        d1 = x_np - self._mean
        self._mean += d1 / self._n_stat
        self._m2 += d1 * (x_np - self._mean)

    def predict(self, world_obj: dict, code: str, intent: str, simulate: bool) -> dict:
        feat, gate = extract_features(world_obj, code, intent, simulate)
        with self._lock:
            self.model.eval()
            with torch.no_grad():
                lf, lc, ld = self.model(self._norm(feat).unsqueeze(0))
                pf = float(torch.sigmoid(lf).item())
                pc = float(torch.sigmoid(lc).item())
                dl = float(math.sinh(max(-10.0, min(10.0, float(ld.item())))) * 256.0)
        return dict(p_fail=round(pf, 4), p_changed=round(pc, 4), pred_delta=round(dl, 1), gate=gate, _feat=feat)

    def _grad_step(self, newest_item=None, n_steps: int = 3):
        total_loss = fail_loss = chg_loss = dl_loss = grad_norm = 0.0
        if len(self.fail_buffer) + len(self.ok_buffer) < 4:
            return total_loss, fail_loss, chg_loss, dl_loss, grad_norm

        self.model.train()
        for _ in range(n_steps):
            batch = [newest_item] if newest_item is not None else []
            rem = self.batch_size - len(batch)
            n_f = min(len(self.fail_buffer), max(1, rem // 4)) if self.fail_buffer else 0
            n_o = min(len(self.ok_buffer), rem - n_f) if self.ok_buffer else 0
            if n_f > 0:
                batch.extend(self.fail_buffer[int(i)] for i in self._rng.choice(len(self.fail_buffer), size=n_f, replace=False))
            if n_o > 0:
                batch.extend(self.ok_buffer[int(i)] for i in self._rng.choice(len(self.ok_buffer), size=n_o, replace=False))

            X = torch.stack([self._norm(b[0]) for b in batch])
            YF = torch.tensor([b[1] for b in batch], dtype=torch.float32)
            YC = torch.tensor([b[2] for b in batch], dtype=torch.float32)
            YD = torch.tensor([b[3] for b in batch], dtype=torch.float32)
            n_pos = float(YF.sum().item())
            pw = torch.tensor([min(4.0, (len(YF) - n_pos) / max(1.0, n_pos))], dtype=torch.float32)

            lf, lc, ld = self.model(X)
            l_f = F.binary_cross_entropy_with_logits(lf, YF, pos_weight=pw)
            l_c = F.binary_cross_entropy_with_logits(lc, YC)
            l_d = F.smooth_l1_loss(ld, YD)
            loss = l_f + l_c + 0.5 * l_d
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(nn.utils.clip_grad_norm_(self.model.parameters(), 2.0).item())
            self.opt.step()
            total_loss, fail_loss, chg_loss, dl_loss, grad_norm = (
                float(loss.item()), float(l_f.item()), float(l_c.item()), float(l_d.item()), gn
            )
        return total_loss, fail_loss, chg_loss, dl_loss, grad_norm

    def observe_and_train(
        self, ep_id: int, feat: np.ndarray, y_failed: bool, y_changed: bool, y_delta: float,
        pred_before: Optional[dict] = None, extra_cf: Optional[list] = None,
        n_grad_steps: int = 3, source: str = "live",
    ) -> dict:
        t0 = time.perf_counter()
        yf, yc = float(bool(y_failed)), float(bool(y_changed))
        yd_a = float(math.asinh(float(y_delta) / 256.0))

        with self._lock:
            surprise = 0.0
            if pred_before is not None:
                self.preq_fail_y.append(yf)
                self.preq_fail_p.append(float(pred_before["p_fail"]))
                self.preq_chg_y.append(yc)
                self.preq_chg_p.append(float(pred_before["p_changed"]))
                surprise = 0.5 * (abs(yf - pred_before["p_fail"]) + abs(yc - pred_before["p_changed"]))

            def _push(f_arr, yf_v, yc_v, yd_v, is_cf):
                self._update_stats(f_arr)
                it = (f_arr.copy(), float(yf_v), float(yc_v), float(yd_v), bool(is_cf))
                if yf_v >= 0.5:
                    self.fail_buffer.append(it)
                    if len(self.fail_buffer) > self.fail_cap:
                        self.fail_buffer = self.fail_buffer[-self.fail_cap :]
                else:
                    self.ok_buffer.append(it)
                    if len(self.ok_buffer) > self.ok_cap:
                        self.ok_buffer = self.ok_buffer[-self.ok_cap :]
                return it

            newest = _push(feat, yf, yc, yd_a, False)
            self.n_factual += 1
            if extra_cf:
                for cf_f, cf_fail, cf_chg, cf_dl in extra_cf:
                    _push(cf_f, float(bool(cf_fail)), float(bool(cf_chg)), float(math.asinh(float(cf_dl) / 256.0)), True)
                    self.n_cf += 1

            total_loss, fail_loss, chg_loss, dl_loss, grad_norm = self._grad_step(newest, n_steps=n_grad_steps)
            wnorm = float(math.sqrt(sum(float((p.data ** 2).sum().item()) for p in self.model.parameters())))
            self.step_count += 1

            pf_acc = pc_acc = pf_auc = None
            if len(self.preq_fail_y) >= 4:
                fy, fp = np.array(self.preq_fail_y), np.array(self.preq_fail_p)
                cy, cp = np.array(self.preq_chg_y), np.array(self.preq_chg_p)
                pf_acc = round(float(((fp >= 0.5) == (fy >= 0.5)).mean()), 4)
                pc_acc = round(float(((cp >= 0.5) == (cy >= 0.5)).mean()), 4)
                pf_auc = compute_auroc(fy, fp)

            rec = dict(
                step=self.step_count, ep_id=ep_id, ts=time.strftime("%H:%M:%S"), source=source,
                total_loss=round(total_loss, 4), fail_loss=round(fail_loss, 4),
                chg_loss=round(chg_loss, 4), delta_loss=round(dl_loss, 4),
                grad_norm=round(grad_norm, 4), weight_norm=round(wnorm, 3),
                surprise=round(surprise, 4), preq_fail_acc=pf_acc, preq_chg_acc=pc_acc,
                preq_fail_auroc=pf_auc, n_factual=self.n_factual, n_cf=self.n_cf,
                train_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            self.metrics_history.append(rec)
            if len(self.metrics_history) > 300:
                self.metrics_history = self.metrics_history[-300:]
            if source == "live":
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return rec

    def manual_burst(self, n_steps: int = 10) -> Optional[dict]:
        with self._lock:
            if len(self.fail_buffer) + len(self.ok_buffer) < 4:
                return None
            t0 = time.perf_counter()
            total_loss, fail_loss, chg_loss, dl_loss, grad_norm = self._grad_step(None, n_steps=n_steps)
            wnorm = float(math.sqrt(sum(float((p.data ** 2).sum().item()) for p in self.model.parameters())))
            self.step_count += 1
            last = self.metrics_history[-1] if self.metrics_history else {}
            rec = dict(
                step=self.step_count, ep_id=last.get("ep_id", 0), ts=time.strftime("%H:%M:%S"),
                source="manual_burst", total_loss=round(total_loss, 4), fail_loss=round(fail_loss, 4),
                chg_loss=round(chg_loss, 4), delta_loss=round(dl_loss, 4), grad_norm=round(grad_norm, 4),
                weight_norm=round(wnorm, 3), surprise=last.get("surprise", 0.0),
                preq_fail_acc=last.get("preq_fail_acc"), preq_chg_acc=last.get("preq_chg_acc"),
                preq_fail_auroc=last.get("preq_fail_auroc"), n_factual=self.n_factual, n_cf=self.n_cf,
                train_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            self.metrics_history.append(rec)
            return rec


class OpenSkydiveEngine:
    """Evaluates candidate actions via Static Safety Gate + Isolated Dry-Run + Online WM."""

    def __init__(self, trainer: OnlineWorldTrainer, sandbox: ActionSandbox):
        self.trainer = trainer
        self.sandbox = sandbox

    def evaluate_candidates(self, world_obj: dict, options: List[dict], reading: Any = None, mode: str = "drive"):
        evals = []
        cf_samples = []
        for idx, opt in enumerate(options):
            code = opt.get("code") or ""
            intent = opt.get("intent") or ""
            sim = bool(opt.get("simulate"))

            wm_pred = self.trainer.predict(world_obj, code, intent, sim)
            gate = wm_pred["gate"]
            dry = self.sandbox.run(world_obj, code, reading=reading, simulate=True)

            if mode == "hybrid-veto":
                risk_pen = (3.0 if dry["failed"] else 0.0) + 1.5 * wm_pred["p_fail"] + 1.0 * gate["risk"]
                prog_gain = (0.8 if (dry["changes"] and not sim) else 0.0) + 0.4 * wm_pred["p_changed"]
            else:
                risk_pen = (4.0 if dry["failed"] else 0.0) + 1.5 * gate["risk"]
                prog_gain = (1.0 if (dry["changes"] and not sim) else 0.0) + (0.2 if not sim else 0.0)

            blocked = (not gate["safe"]) or dry["failed"]
            evals.append(dict(
                opt_idx=idx, intent=intent[:150], simulate=sim, code_len=len(code),
                gate_safe=gate["safe"], gate_risk=gate["risk"], gate_reasons=gate["reasons"],
                dry_failed=dry["failed"], dry_changed=bool(dry["changes"]) and not sim and not dry["failed"],
                dry_delta=0 if (sim or dry["failed"]) else dry["delta"], dry_error=dry["error"][:120],
                wm_p_fail=wm_pred["p_fail"], wm_p_changed=wm_pred["p_changed"],
                wm_pred_delta=wm_pred["pred_delta"], score=round(prog_gain - risk_pen, 4),
                blocked=blocked, _feat=wm_pred["_feat"], _wm_pred=wm_pred,
            ))

        chosen_idx = max(range(len(evals)), key=lambda i: (evals[i]["score"], -i))
        if evals and evals[0]["blocked"] and chosen_idx != 0:
            self.trainer.gate_blocks += 1

        for e in evals:
            if e["opt_idx"] != chosen_idx and e["code_len"] > 0:
                cf_samples.append((e["_feat"], e["dry_failed"], e["dry_changed"], e["dry_delta"]))

        public_evals = [{k: v for k, v in e.items() if not k.startswith("_")} for e in evals]
        return chosen_idx, public_evals, evals[chosen_idx], cf_samples
