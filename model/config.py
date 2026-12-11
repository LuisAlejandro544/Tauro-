"""
Configuración y cálculo de parámetros de Tauro (`model/config.py`).

Lógica y propósito:
Define la estructura `TauroConfig` y una función en Python puro para calcular exactamente
cuántos parámetros totales y activos por token tiene la configuración elegida, permitiendo
validar presupuestos de memoria antes incluso de instanciar tensores en PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class TauroConfig:
    """Hiperparámetros estructurales del bloque de lenguaje Tauro-MoE."""

    model_name: str = "tauro-250m-moe"
    vocab_size: int = 16384
    max_seq_len: int = 2048
    dim: int = 768
    n_layers: int = 15
    n_heads: int = 12
    n_kv_heads: int = 4
    num_experts: int = 8
    top_k: int = 2
    expert_dim: int = 768
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    moe_aux_loss_coef: float = 0.01

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) debe ser divisible entre n_heads ({self.n_heads}).")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) debe ser múltiplo de n_kv_heads ({self.n_kv_heads})."
            )
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError(
                f"top_k ({self.top_k}) debe estar entre 1 y num_experts ({self.num_experts})."
            )

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @classmethod
    def from_yaml(cls, path: Path) -> "TauroConfig":
        """Carga una configuración desde un archivo YAML."""
        import yaml

        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        valid_fields = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid_fields)


def estimate_parameter_counts(cfg: TauroConfig) -> dict[str, int]:
    """
    Calcula de forma exacta el número de parámetros totales y activos por token.
    Útil para verificar que el modelo ronde los ~250M totales y ~89M activos.
    """
    embed_params = cfg.vocab_size * cfg.dim
    lm_head_params = 0 if cfg.tie_word_embeddings else embed_params

    # Atención por capa: wq + wk + wv + wo + 2 RMSNorms
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    attn_per_layer = (
        cfg.dim * q_dim
        + cfg.dim * kv_dim
        + cfg.dim * kv_dim
        + q_dim * cfg.dim
        + 2 * cfg.dim
    )

    # Experto SwiGLU: w_gate + w_up + w_down
    params_per_expert = 3 * cfg.dim * cfg.expert_dim
    router_per_layer = cfg.dim * cfg.num_experts
    moe_total_per_layer = router_per_layer + cfg.num_experts * params_per_expert
    moe_active_per_layer = router_per_layer + cfg.top_k * params_per_expert

    final_norm_params = cfg.dim

    total_params = (
        embed_params
        + lm_head_params
        + cfg.n_layers * (attn_per_layer + moe_total_per_layer)
        + final_norm_params
    )
    active_params = (
        embed_params
        + lm_head_params
        + cfg.n_layers * (attn_per_layer + moe_active_per_layer)
        + final_norm_params
    )

    return {
        "total_params": total_params,
        "active_params": active_params,
        "embed_params": embed_params,
        "attn_params": cfg.n_layers * attn_per_layer,
        "moe_total_params": cfg.n_layers * moe_total_per_layer,
        "moe_active_params": cfg.n_layers * moe_active_per_layer,
    }
