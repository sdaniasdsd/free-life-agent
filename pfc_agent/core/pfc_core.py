"""Self-contained PFC Controller, Hormone Appraisal System, and Hippocampus Memory.

Zero external repository dependencies; runs 100% offline on CPU.
"""
import hashlib
import math
import re
from typing import Dict, List, Tuple

import numpy as np

RE_TOK = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+")


def text_embed(text: str, dim: int = 128) -> np.ndarray:
    """Fast deterministic signed-hash embedding (zero external model download)."""
    v = np.zeros(dim, dtype=np.float32)
    toks = RE_TOK.findall(text or "")
    for i, tok in enumerate(toks[:384]):
        h = int(hashlib.blake2b(tok.encode("utf8"), digest_size=4).hexdigest(), 16)
        v[h % dim] += 1.0 if (h & 1) else -1.0
        if i + 1 < len(toks):
            bg = tok + "_" + toks[i + 1]
            h2 = int(hashlib.blake2b(bg.encode("utf8"), digest_size=4).hexdigest(), 16)
            v[h2 % dim] += 0.5 if (h2 & 1) else -0.5
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else v


class HormoneSystem:
    """Biological neuromodulator dynamics with appraisal update and manual override."""

    def __init__(self):
        self.hormones: Dict[str, float] = dict(
            dopamine=0.65,
            serotonin=0.60,
            cortisol=0.25,
            norepinephrine=0.35,
            oxytocin=0.50,
        )

    def _clamp(self, x: float) -> float:
        return round(max(0.02, min(0.99, float(x))), 4)

    def apply_appraisal(self, progress: float, risk: float, surprise: float, contact: float):
        h = self.hormones
        # Natural homeostatic drift + event-driven modulation
        h["dopamine"] = self._clamp(h["dopamine"] * 0.92 + 0.08 * 0.55 + 0.14 * progress - 0.16 * risk + 0.05 * surprise)
        h["serotonin"] = self._clamp(h["serotonin"] * 0.94 + 0.06 * 0.60 + 0.08 * progress - 0.18 * risk - 0.06 * surprise)
        h["cortisol"] = self._clamp(h["cortisol"] * 0.90 + 0.10 * 0.25 + 0.28 * risk + 0.10 * surprise - 0.07 * progress)
        h["norepinephrine"] = self._clamp(h["norepinephrine"] * 0.88 + 0.12 * 0.35 + 0.20 * surprise + 0.18 * risk)
        h["oxytocin"] = self._clamp(h["oxytocin"] * 0.95 + 0.05 * 0.50 + 0.15 * contact - 0.08 * risk)
        return dict(h)

    def override(self, values: Dict[str, float]):
        for k in ("dopamine", "serotonin", "cortisol", "norepinephrine", "oxytocin"):
            if k in values:
                self.hormones[k] = self._clamp(values[k])
        return dict(self.hormones)


class HippocampusMemory:
    """Non-parametric episodic memory bank with cosine recall."""

    def __init__(self, cap: int = 512):
        self.cap = cap
        self.bank: List[Tuple[int, np.ndarray, dict]] = []

    def add(self, ep_id: int, text: str, meta: dict):
        self.bank.append((ep_id, text_embed(text), meta))
        if len(self.bank) > self.cap:
            self.bank = self.bank[-self.cap :]

    def recall(self, query_text: str, top_k: int = 4) -> List[dict]:
        if not self.bank:
            return []
        q = text_embed(query_text)
        scored = [(float(np.dot(q, vec)), eid, meta) for eid, vec, meta in self.bank]
        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for sim, eid, meta in scored[:top_k]:
            out.append(dict(id=eid, similarity=round(sim, 3), **meta))
        return out


class PFCController:
    """Maintains recurrent PFC hidden state, hormones, and episodic recall."""

    def __init__(self, hidden_dim: int = 32, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W_in = rng.normal(0, 0.25, size=(hidden_dim, 8)).astype(np.float32)
        self.W_h = rng.normal(0, 0.15, size=(hidden_dim, hidden_dim)).astype(np.float32)
        self.h = np.zeros(hidden_dim, dtype=np.float32)
        self.hormones = HormoneSystem()
        self.memory = HippocampusMemory(cap=512)

    def read(self, obs_text: str, contact: bool = False, ongoing: bool = True) -> dict:
        hm = self.hormones.hormones
        # High cortisol / low serotonin expands recall depth (biological vigilance)
        top_k = 6 if (hm["cortisol"] > 0.65 or hm["norepinephrine"] > 0.65) else 3
        matches = self.memory.recall(obs_text, top_k=top_k)
        top_sim = matches[0]["similarity"] if matches else 0.0

        feat = np.array([
            float(contact),
            float(ongoing),
            top_sim,
            hm["dopamine"],
            hm["serotonin"],
            hm["cortisol"],
            hm["norepinephrine"],
            hm["oxytocin"],
        ], dtype=np.float32)
        self.h = np.tanh(self.W_in @ feat + self.W_h @ self.h)
        h_norm = round(float(np.linalg.norm(self.h)), 3)

        if hm["cortisol"] > 0.72:
            action = "RECALL_DEEP"
        elif contact:
            action = "ENGAGE_DIALOG"
        elif hm["dopamine"] < 0.22:
            action = "CONSERVE"
        else:
            action = "CONTINUE"

        return dict(
            action=action,
            hidden_norm=h_norm,
            matches=matches,
            hormones=dict(hm),
        )

    def write(self, ep_id: int, text: str, meta: dict, changed: bool, failed: bool, surprise: float, contact: bool) -> dict:
        self.memory.add(ep_id, text, meta)
        hm = self.hormones.apply_appraisal(
            progress=float(changed),
            risk=float(failed),
            surprise=float(surprise),
            contact=float(contact),
        )
        return dict(hormones=hm)
