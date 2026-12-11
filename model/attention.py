"""
Bloques de normalización y atención moderna de Tauro (`model/attention.py`).

Lógica y propósito:
Implementa:
1. `RMSNorm`: Normalización ligera y estable usada en Transformers modernos.
2. `RotaryEmbedding` (RoPE) y rotación de pares complejos: Permite codificar posición
   relativa para manejar conversaciones cortas o largas sin tablas de posición fijas.
3. `GroupedQueryAttention` (GQA): Comparte cabezas de Key/Value entre varias cabezas de
   Query (`12` Q vs `4` KV en Tauro 250M), reduciendo 3 veces la memoria KV-cache en móvil.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import TauroConfig


class RMSNorm(nn.Module):
    """Normalización RMS estable en precisión mixta (fp16/fp32)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precalcula cosenos y senos para Rotary Position Embeddings (RoPE)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    emb = torch.cat((freqs, freqs), dim=-1)   # (seq_len, head_dim)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rota la segunda mitad de cada cabeza para aplicar RoPE."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aplica embeddings rotatorios a Query y Key manteniendo forma (B, H, T, D)."""
    cos_b = cos.unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin_b = sin.unsqueeze(0).unsqueeze(0).to(q.dtype)
    q_rot = (q * cos_b) + (rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (rotate_half(k) * sin_b)
    return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    """Atención causal con Grouped-Query Attention (GQA) y soporte de KV-cache."""

    def __init__(self, cfg: TauroConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.dropout = cfg.dropout

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape

        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, rope_cos, rope_sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        present_kv = (k, v) if use_cache else None

        # Expandir cabezas KV para emparejar con las cabezas Q en GQA.
        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        # Durante generación paso a paso (seq_len == 1 con caché previo) no hace falta máscara causal.
        is_causal = seq_len > 1 and past_kv is None
        attn_out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.wo(attn_out), present_kv
