"""
Capa Mixture of Experts (MoE) para Tauro (`model/moe.py`).

Lógica y propósito:
En lugar de activar una red densa gigante para cada token, el router calcula qué `top_k`
expertos (2 de 8 en Tauro-250M) son los más adecuados para cada palabra/token.
Incluye:
- Router calculado en `float32` para evitar inestabilidad numérica en `fp16` (T4).
- Expertos `SwiGLU` independientes.
- Pérdida auxiliar de balanceo (`aux_loss`) estilo Switch Transformer para evitar que
  todos los tokens caigan siempre en 1 o 2 expertos dejando muertos a los demás.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import TauroConfig


class SwiGLUExpert(nn.Module):
    """Red feed-forward SwiGLU individual para cada experto del MoE."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MoELayer(nn.Module):
    """Capa MoE con enrutamiento Top-K y pérdida auxiliar de balanceo entre expertos."""

    def __init__(self, cfg: TauroConfig) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.router = nn.Linear(cfg.dim, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(cfg.dim, cfg.expert_dim) for _ in range(cfg.num_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        flat_x = x.view(-1, dim)  # (N, dim) donde N = B * T
        num_tokens = flat_x.shape[0]

        # Softmax del router siempre en float32 para estabilidad en entrenamiento fp16.
        router_logits = self.router(flat_x).float()
        router_probs = F.softmax(router_logits, dim=-1)

        topk_probs, topk_indices = torch.topk(router_probs, k=self.top_k, dim=-1)
        topk_weights = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)

        # Pérdida auxiliar de balanceo: num_experts * sum(f_i * P_i)
        # Penaliza cuando el router sobrecarga solo a unos pocos expertos.
        expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).float()
        tokens_per_expert = expert_mask.sum(dim=1).mean(dim=0) / float(self.top_k)
        mean_prob_per_expert = router_probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(tokens_per_expert * mean_prob_per_expert)

        out = torch.zeros_like(flat_x)
        topk_weights_cast = topk_weights.to(flat_x.dtype)

        # Despacho por experto: solo procesa los tokens asignados a cada experto.
        for expert_idx, expert in enumerate(self.experts):
            # Posiciones (token_idx, k_slot) donde fue elegido este experto.
            token_indices, slot_indices = torch.where(topk_indices == expert_idx)
            if token_indices.numel() == 0:
                continue
            expert_input = flat_x.index_select(0, token_indices)
            expert_output = expert(expert_input)
            weights = topk_weights_cast[token_indices, slot_indices].unsqueeze(-1)
            out.index_add_(0, token_indices, expert_output * weights)

        return out.view(bsz, seq_len, dim), aux_loss
