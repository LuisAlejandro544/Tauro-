"""
Ensamblaje completo del modelo Tauro-MoE (`model/tauro.py`).

Lógica y propósito:
Une los embeddings compartidos (tied embeddings), la pila de bloques Transformer con
GQA + MoE, el cálculo de pérdida total (Cross-Entropy + aux_loss de MoE) y un método
`generate()` con KV-cache, temperature, top-k y top-p para probar respuestas en español.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.attention import GroupedQueryAttention, RMSNorm, precompute_rope_freqs
from model.config import TauroConfig
from model.moe import MoELayer


class TauroBlock(nn.Module):
    """Un bloque Transformer Pre-Norm con atención GQA y capa MoE."""

    def __init__(self, cfg: TauroConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.moe_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.moe = MoELayer(cfg)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, present_kv = self.attn(
            self.attn_norm(x),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        x = x + attn_out

        moe_out, aux_loss = self.moe(self.moe_norm(x))
        x = x + moe_out
        return x, aux_loss, present_kv


class TauroModel(nn.Module):
    """Modelo de lenguaje decoder-only Tauro con MoE."""

    def __init__(self, cfg: TauroConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TauroBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        rope_cos, rope_sin = precompute_rope_freqs(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        self.apply(self._init_weights)
        # Escalado residual en proyecciones de salida para estabilizar entrenamiento profundo.
        residual_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=residual_std)
            for expert in layer.moe.experts:
                nn.init.normal_(expert.w_down.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        """Cuenta los parámetros únicos entrenables del modelo."""
        return sum(p.numel() for p in set(self.parameters()))

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> dict[str, torch.Tensor | list[tuple[torch.Tensor, torch.Tensor]] | None]:
        _, seq_len = input_ids.shape
        past_len = past_kvs[0][0].shape[2] if past_kvs is not None else 0
        end_pos = past_len + seq_len
        if end_pos > self.cfg.max_seq_len:
            raise ValueError(
                f"Longitud total ({end_pos}) excede max_seq_len ({self.cfg.max_seq_len})."
            )

        cos = self.rope_cos[past_len:end_pos]
        sin = self.rope_sin[past_len:end_pos]

        x = self.tok_embeddings(input_ids)
        total_aux_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        next_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None

        for idx, layer in enumerate(self.layers):
            layer_past = past_kvs[idx] if past_kvs is not None else None
            x, aux_loss, present_kv = layer(
                x,
                rope_cos=cos,
                rope_sin=sin,
                past_kv=layer_past,
                use_cache=use_cache,
            )
            total_aux_loss = total_aux_loss + aux_loss
            if next_kvs is not None and present_kv is not None:
                next_kvs.append(present_kv)

        x = self.final_norm(x)
        logits = self.lm_head(x)
        mean_aux_loss = total_aux_loss / float(self.cfg.n_layers)

        loss = None
        ce_loss = None
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)).float(),
                targets.view(-1),
                ignore_index=-100,
            )
            loss = ce_loss + self.cfg.moe_aux_loss_coef * mean_aux_loss

        return {
            "logits": logits,
            "loss": loss,
            "ce_loss": ce_loss,
            "aux_loss": mean_aux_loss,
            "past_kvs": next_kvs,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Genera tokens de forma autoregresiva usando KV-cache para inferencia rápida."""
        was_training = self.training
        self.eval()

        out_ids = input_ids
        past_kvs = None
        next_input = input_ids

        for _ in range(max_new_tokens):
            if out_ids.shape[1] >= self.cfg.max_seq_len:
                break
            outputs = self(next_input, past_kvs=past_kvs, use_cache=True)
            logits = outputs["logits"][:, -1, :].float()
            past_kvs = outputs["past_kvs"]

            if temperature <= 0.0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    k_val = min(top_k, logits.size(-1))
                    cutoff = torch.topk(logits, k_val, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum_probs = torch.cumsum(probs, dim=-1)
                    remove_mask = cum_probs > top_p
                    remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                    remove_mask[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                    logits = torch.scatter(
                        torch.full_like(logits, float("-inf")),
                        dim=-1,
                        index=sorted_idx,
                        src=sorted_logits,
                    )
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            out_ids = torch.cat((out_ids, next_token), dim=1)
            next_input = next_token

            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break

        if was_training:
            self.train()
        return out_ids
