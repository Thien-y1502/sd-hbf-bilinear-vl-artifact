"""Exact PyTorch reimplementation of SD-HBF and bilinear baseline heads.

Matches the frozen Stage-2 architecture (d=192, u=192, r=32, alpha=0.25,
128-unit GELU binary head with dropout=0.20) for arbitrary frozen backbone
embedding dimension d0 (512 for ViT-B-32; 768 for ViT-B-16-SigLIP).
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


PROJ_DIM = 192
FUSION_DIM = 192
HIROTA_RANK = 32
LOCKED_ALPHA = 0.25
HEAD_HIDDEN = 128
DROPOUT = 0.20


def power_l2(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Signed square-root power normalization followed by L2 scaling."""
    y = torch.sign(x) * torch.sqrt(torch.abs(x) + eps)
    return F.normalize(y, p=2, dim=-1)


class ModalityProjection(nn.Module):
    def __init__(self, d_in: int, d_proj: int = PROJ_DIM) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_proj, bias=False)
        self.ln = nn.LayerNorm(d_proj, eps=1e-3)  # matches Keras LayerNormalization default eps=1e-3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.ln(self.proj(x))
        return F.normalize(z, p=2, dim=-1)


class AdaptiveHirotaCore(nn.Module):
    """Shared Hirota-inspired bilinear operator B_alpha(v, t)."""

    def __init__(self, d_in: int = PROJ_DIM, units: int = FUSION_DIM, rank: int = HIROTA_RANK, alpha: float = LOCKED_ALPHA) -> None:
        super().__init__()
        self.units = int(units)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.W1 = nn.Parameter(torch.empty(d_in, units))
        self.W2 = nn.Parameter(torch.empty(d_in, units))
        self.W3 = nn.Parameter(torch.empty(d_in, rank))
        self.W4 = nn.Parameter(torch.empty(d_in, rank))
        self.V = nn.Parameter(torch.empty(rank, units))
        self.bias = nn.Parameter(torch.zeros(units))
        for p in (self.W1, self.W2, self.W3, self.W4, self.V):
            nn.init.xavier_uniform_(p)

    def forward(self, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = (v @ self.W1) * (t @ self.W2)
        low = (v @ self.W3) * (t @ self.W4)
        b = low @ self.V
        return h + self.alpha * b + self.bias


class BinaryHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = HEAD_HIDDEN, dropout: float = DROPOUT) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


class HirotaExchangeHead(nn.Module):
    """Shared-operator exchange variants: RAW_BIDIR, SIGNED_EO, ABS_EO, ORBIT_AVG, PLUS_ONLY, ODD_ONLY, ODD_SIGNED_ONLY."""

    VARIANTS = {"RAW_BIDIR", "SIGNED_EO", "ABS_EO", "ORBIT_AVG", "PLUS_ONLY", "ODD_ONLY", "ODD_SIGNED_ONLY"}

    def __init__(self, d0: int, mode: str = "ABS_EO") -> None:
        super().__init__()
        if mode not in self.VARIANTS:
            raise ValueError(f"Unknown mode {mode}")
        self.mode = mode
        self.v_proj = ModalityProjection(d0, PROJ_DIM)
        self.t_proj = ModalityProjection(d0, PROJ_DIM)
        self.hirota = AdaptiveHirotaCore(PROJ_DIM, FUSION_DIM, HIROTA_RANK, LOCKED_ALPHA)
        feat_dim = FUSION_DIM if mode in {"PLUS_ONLY", "ODD_ONLY", "ODD_SIGNED_ONLY"} else 2 * FUSION_DIM
        self.head = BinaryHead(feat_dim, HEAD_HIDDEN, DROPOUT)

    def extract_coordinates(self, ev: torch.Tensor, et: torch.Tensor) -> Dict[str, torch.Tensor]:
        v = self.v_proj(ev)
        t = self.t_proj(et)
        b_vt = self.hirota(v, t)
        b_tv = self.hirota(t, v)
        hp_raw = 0.5 * (b_vt + b_tv)
        hm_raw = 0.5 * (b_vt - b_tv)
        return {
            "v": v,
            "t": t,
            "b_vt": b_vt,
            "b_tv": b_tv,
            "hp_raw": hp_raw,
            "hm_raw": hm_raw,
            "hp_norm": power_l2(hp_raw),
            "hm_signed_norm": power_l2(hm_raw),
            "hm_abs_norm": power_l2(torch.abs(hm_raw)),
            "hm_l2_scalar": torch.linalg.norm(hm_raw, dim=-1),
        }

    def forward_logits_and_probs(self, ev: torch.Tensor, et: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = self.extract_coordinates(ev, et)
        if self.mode == "RAW_BIDIR":
            z = torch.cat([power_l2(c["b_vt"]), power_l2(c["b_tv"])], dim=-1)
            logits = self.head(z)
            return logits, torch.sigmoid(logits)
        if self.mode == "SIGNED_EO":
            z = torch.cat([c["hp_norm"], c["hm_signed_norm"]], dim=-1)
            logits = self.head(z)
            return logits, torch.sigmoid(logits)
        if self.mode == "ABS_EO":
            z = torch.cat([c["hp_norm"], c["hm_abs_norm"]], dim=-1)
            logits = self.head(z)
            return logits, torch.sigmoid(logits)
        if self.mode == "PLUS_ONLY":
            logits = self.head(c["hp_norm"])
            return logits, torch.sigmoid(logits)
        if self.mode == "ODD_ONLY":
            logits = self.head(c["hm_abs_norm"])
            return logits, torch.sigmoid(logits)
        if self.mode == "ODD_SIGNED_ONLY":
            logits = self.head(c["hm_signed_norm"])
            return logits, torch.sigmoid(logits)
        # ORBIT_AVG: probability-level average over +hm and -hm
        z_pos = torch.cat([c["hp_norm"], c["hm_signed_norm"]], dim=-1)
        z_neg = torch.cat([c["hp_norm"], -c["hm_signed_norm"]], dim=-1)
        p1 = torch.sigmoid(self.head(z_pos))
        p2 = torch.sigmoid(self.head(z_neg))
        p = 0.5 * (p1 + p2)
        p_clamped = p.clamp(1e-6, 1.0 - 1e-6)
        logits = torch.log(p_clamped / (1.0 - p_clamped))
        return logits, p

    def forward(self, ev: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        _, probs = self.forward_logits_and_probs(ev, et)
        return probs


class MUTANHead(nn.Module):
    def __init__(self, d0: int, rank: int = 5) -> None:
        super().__init__()
        self.rank = int(rank)
        self.v_proj = ModalityProjection(d0, PROJ_DIM)
        self.t_proj = ModalityProjection(d0, PROJ_DIM)
        self.Wv = nn.Parameter(torch.empty(PROJ_DIM, FUSION_DIM * self.rank))
        self.Wt = nn.Parameter(torch.empty(PROJ_DIM, FUSION_DIM * self.rank))
        self.bias = nn.Parameter(torch.zeros(FUSION_DIM))
        nn.init.xavier_uniform_(self.Wv)
        nn.init.xavier_uniform_(self.Wt)
        self.head = BinaryHead(FUSION_DIM, HEAD_HIDDEN, DROPOUT)

    def forward(self, ev: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        v = self.v_proj(ev)
        t = self.t_proj(et)
        pv = (v @ self.Wv).view(-1, FUSION_DIM, self.rank)
        pt = (t @ self.Wt).view(-1, FUSION_DIM, self.rank)
        z = power_l2((pv * pt).sum(dim=-1) + self.bias)
        return torch.sigmoid(self.head(z))


class MFBHead(nn.Module):
    def __init__(self, d0: int, factor: int = 2) -> None:
        super().__init__()
        self.factor = int(factor)
        self.v_proj = ModalityProjection(d0, PROJ_DIM)
        self.t_proj = ModalityProjection(d0, PROJ_DIM)
        self.mfb_v = nn.Linear(PROJ_DIM, FUSION_DIM * self.factor, bias=False)
        self.mfb_t = nn.Linear(PROJ_DIM, FUSION_DIM * self.factor, bias=False)
        self.head = BinaryHead(FUSION_DIM, HEAD_HIDDEN, DROPOUT)

    def forward(self, ev: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        v = self.v_proj(ev)
        t = self.t_proj(et)
        z = (self.mfb_v(v) * self.mfb_t(t)).view(-1, FUSION_DIM, self.factor).sum(dim=-1)
        return torch.sigmoid(self.head(power_l2(z)))


class BLOCKHead(nn.Module):
    def __init__(self, d0: int, blocks: int = 4, rank: int = 1) -> None:
        super().__init__()
        assert FUSION_DIM % blocks == 0
        self.blocks = int(blocks)
        self.rank = int(rank)
        self.block_out = FUSION_DIM // self.blocks
        hidden = self.block_out * self.rank
        self.v_proj = ModalityProjection(d0, PROJ_DIM)
        self.t_proj = ModalityProjection(d0, PROJ_DIM)
        self.Wv = nn.ParameterList([nn.Parameter(torch.empty(PROJ_DIM, hidden)) for _ in range(self.blocks)])
        self.Wt = nn.ParameterList([nn.Parameter(torch.empty(PROJ_DIM, hidden)) for _ in range(self.blocks)])
        self.Wo = nn.ParameterList([nn.Parameter(torch.empty(hidden, self.block_out)) for _ in range(self.blocks)])
        for p in [*self.Wv, *self.Wt, *self.Wo]:
            nn.init.xavier_uniform_(p)
        self.bias = nn.Parameter(torch.zeros(FUSION_DIM))
        self.head = BinaryHead(FUSION_DIM, HEAD_HIDDEN, DROPOUT)

    def forward(self, ev: torch.Tensor, et: torch.Tensor) -> torch.Tensor:
        v = self.v_proj(ev)
        t = self.t_proj(et)
        outs = [((v @ self.Wv[b]) * (t @ self.Wt[b])) @ self.Wo[b] for b in range(self.blocks)]
        z = power_l2(torch.cat(outs, dim=-1) + self.bias)
        return torch.sigmoid(self.head(z))


def build_head(name: str, d0: int) -> nn.Module:
    if name in HirotaExchangeHead.VARIANTS:
        return HirotaExchangeHead(d0, mode=name)
    if name == "MUTAN_r1":
        return MUTANHead(d0, rank=1)
    if name == "MUTAN_r5":
        return MUTANHead(d0, rank=5)
    if name == "MFB_f2":
        return MFBHead(d0, factor=2)
    if name == "MFB_f5":
        return MFBHead(d0, factor=5)
    if name == "BLOCK_r1":
        return BLOCKHead(d0, blocks=4, rank=1)
    if name == "BLOCK_r4":
        return BLOCKHead(d0, blocks=4, rank=4)
    raise ValueError(f"Unknown model name: {name}")


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def approx_head_flops_batch1(name: str, d0: int) -> int:
    """Analytical multiply-add FLOP count (2 * MACs) for batch=1 head forward pass."""
    proj = 2 * (2 * d0 * PROJ_DIM)
    if name in HirotaExchangeHead.VARIANTS:
        # B(v,t) + B(t,v) each evaluates W1,W2,W3,W4,V
        op_once = 2 * (PROJ_DIM * FUSION_DIM * 2 + PROJ_DIM * HIROTA_RANK * 2 + HIROTA_RANK * FUSION_DIM)
        calls = 2
        in_dim = FUSION_DIM if name in {"PLUS_ONLY", "ODD_ONLY", "ODD_SIGNED_ONLY"} else 2 * FUSION_DIM
        head_calls = 2 if name == "ORBIT_AVG" else 1
        head = head_calls * 2 * (in_dim * HEAD_HIDDEN + HEAD_HIDDEN)
        return proj + calls * op_once + head
    if name.startswith("MUTAN_r"):
        r = int(name.split("_r")[1])
        op = 2 * (2 * PROJ_DIM * FUSION_DIM * r)
        head = 2 * (FUSION_DIM * HEAD_HIDDEN + HEAD_HIDDEN)
        return proj + op + head
    if name.startswith("MFB_f"):
        f = int(name.split("_f")[1])
        op = 2 * (2 * PROJ_DIM * FUSION_DIM * f)
        head = 2 * (FUSION_DIM * HEAD_HIDDEN + HEAD_HIDDEN)
        return proj + op + head
    if name.startswith("BLOCK_r"):
        r = int(name.split("_r")[1])
        blocks = 4
        bo = FUSION_DIM // blocks
        hidden = bo * r
        op = blocks * 2 * (2 * PROJ_DIM * hidden + hidden * bo)
        head = 2 * (FUSION_DIM * HEAD_HIDDEN + HEAD_HIDDEN)
        return proj + op + head
    raise ValueError(name)
