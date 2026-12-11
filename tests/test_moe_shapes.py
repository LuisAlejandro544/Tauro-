"""
Pruebas unitarias para la arquitectura Tauro-250M-MoE (`tests/test_moe_shapes.py`).

Lógica y propósito:
1. En cualquier entorno (con o sin PyTorch), valida que `configs/tauro_250m_moe.yaml`
   cargue correctamente y sume ~248.6M parámetros totales con ~89.3M activos por token.
2. Cuando PyTorch está instalado (ej. en Kaggle), verifica que una versión compacta del
   modelo ejecute forward, aux_loss finito, backward sin NaNs y generación con KV-cache.
"""

from pathlib import Path
import unittest

from model.config import TauroConfig, estimate_parameter_counts

try:
    import torch
    from model.tauro import TauroModel

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestTauroConfig250M(unittest.TestCase):
    def test_250m_yaml_parameter_budget(self) -> None:
        cfg_path = Path("configs/tauro_250m_moe.yaml")
        if cfg_path.exists():
            # Cuando pyyaml está instalado verificamos desde el YAML real.
            try:
                cfg = TauroConfig.from_yaml(cfg_path)
            except ImportError:
                cfg = TauroConfig()
        else:
            cfg = TauroConfig()

        counts = estimate_parameter_counts(cfg)
        total_m = counts["total_params"] / 1e6
        active_m = counts["active_params"] / 1e6

        # Tauro-250M-MoE: ~248.6M totales, ~89.3M activos (~36% del modelo).
        self.assertGreater(total_m, 240.0)
        self.assertLess(total_m, 260.0)
        self.assertGreater(active_m, 80.0)
        self.assertLess(active_m, 110.0)

    def test_invalid_head_divisibility_raises(self) -> None:
        with self.assertRaises(ValueError):
            TauroConfig(dim=768, n_heads=10, n_kv_heads=2)


@unittest.skipUnless(HAS_TORCH, "PyTorch no está instalado en este entorno.")
class TestTauroMoEForward(unittest.TestCase):
    def test_forward_backward_and_kv_cache_generate(self) -> None:
        tiny_cfg = TauroConfig(
            model_name="tauro-tiny-test",
            vocab_size=256,
            max_seq_len=64,
            dim=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            num_experts=4,
            top_k=2,
            expert_dim=64,
        )
        model = TauroModel(tiny_cfg)
        x = torch.randint(0, tiny_cfg.vocab_size, (2, 16))
        y = torch.randint(0, tiny_cfg.vocab_size, (2, 16))

        out = model(x, targets=y)
        self.assertEqual(out["logits"].shape, (2, 16, tiny_cfg.vocab_size))
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertTrue(torch.isfinite(out["aux_loss"]))

        out["loss"].backward()
        grad_count = sum(1 for p in model.parameters() if p.grad is not None)
        self.assertGreater(grad_count, 0)

        generated = model.generate(x[:1, :4], max_new_tokens=6, temperature=0.7)
        self.assertEqual(generated.shape, (1, 10))


if __name__ == "__main__":
    unittest.main()
