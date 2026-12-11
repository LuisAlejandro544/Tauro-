# Estructura del Repositorio — Proyecto Tauro

Esta es la arquitectura modular recomendada para organizar el código de entrenamiento de **Tauro** en GitHub y ejecutarlo limpiamente desde **Kaggle**. Cada archivo debe tener una única responsabilidad y comentarios claros que expliquen su lógica.

```text
tauro/
├── README.md                    # Descripción general y guía rápida GitHub -> Kaggle
├── ROADMAP.md                   # Fases del proyecto y estrategia de datasets
├── STRUCTURE.md                 # Este documento: mapa de carpetas y módulos
├── AI_CONTEXT.md                # Contexto compartido para IAs y colaboradores
├── AGENTS.md                    # Reglas de desarrollo y curación de datos
├── README_AI.md                 # Ficha técnica del modelo, tokens y arquitectura
│
├── configs/                     # Configuraciones en YAML (sin tocar código al ajustar hiperparámetros)
│   ├── datasets_es.yaml         # Mezcla 45% OpenSubtitles ES / 35% FineWeb-2 ES / 20% Chats filtrados
│   ├── tokenizer_es.yaml        # Vocabulario (16,384 tokens) y tokens especiales de Tauro
│   ├── tauro_250m_moe.yaml      # Arquitectura Tauro-250M-MoE (15 capas, 8 expertos Top-2, GQA)
│   └── train_stage1_es.yaml     # Learning rate, fp16, gradient accumulation y rotación de checkpoints
│
├── data/                        # Scripts de descarga, limpieza y mezcla de datasets
│   ├── download_es.py           # Streaming 45/35/20 de OpenSubtitles ES, FineWeb-2, OASST2 y WildChat
│   ├── clean_antislop.py        # Filtros anti-frases robóticas ("como modelo de lenguaje...") y spam
│   ├── chat_screenshot_gen.py   # (Pendiente Fase 2) Generador sintético de capturas de chat en español
│   └── build_shards.py          # Convierte JSONL limpio a shards binarios uint16 (.bin)
│
├── tokenizer/                   # Entrenamiento y validación del tokenizador nativo en español
│   ├── train_tokenizer.py       # Entrena ByteLevel BPE con `tokenizers` + emojis + <think>
│   └── test_tokenizer.py        # Verifica compresión en español, tildes, ñ, emojis y tokens especiales
│
├── model/                       # Arquitectura modular de Tauro-250M-MoE en PyTorch
│   ├── config.py                # Dataclass TauroConfig y cálculo exacto de parámetros totales/activos
│   ├── attention.py             # RMSNorm + RoPE + Grouped-Query Attention (GQA) con KV-cache
│   ├── moe.py                   # Router Top-2 en float32 + expertos SwiGLU + auxiliary load-balance loss
│   ├── vision_encoder.py        # (Pendiente Fase 2) Wrapper del encoder visual ligero integrado
│   ├── projector.py             # (Pendiente Fase 2) Conector MLP / Pixel Shuffle hacia el MoE
│   └── tauro.py                 # Ensamblaje completo de TauroModel + generate() con KV-cache
│
├── train/                       # Scripts de entrenamiento adaptados a GPU de Kaggle (T4 x2 / P100)
│   ├── dataset.py               # ShardDataset con np.memmap para leer .bin con mínima RAM
│   ├── checkpoint_utils.py      # Guardado atómico, rotación y reanudación automática en Kaggle
│   ├── train_base_es.py         # Fase 1: Entrenamiento fp16, GradScaler, cosine LR y --dry-run
│   ├── train_vlm.py             # (Pendiente Fase 2) Alineación de encoder visual + capturas
│   └── train_sft_think.py       # (Pendiente Fase 3) Fine-tuning con <think>...</think>
│
├── eval/                        # Pruebas automáticas de calidad tras entrenar
│   ├── eval_spanish.py          # Evalúa perplejidad, fluidez y cero respuestas robóticas
│   └── eval_think_format.py     # (Pendiente Fase 3) Verifica cierre de </think> y coherencia visual
│
├── kaggle/                      # Notebooks listos para ejecutar con "Save & Run All"
│   ├── 01_prepare_data_and_tok.ipynb
│   └── 02_train_tauro_stage1.ipynb
│
└── tests/                       # Pruebas unitarias rápidas antes de gastar horas de GPU en Kaggle
    ├── test_clean_filters.py    # Verifica el filtro anti-robótico y preservación de emojis/<think>
    ├── test_pipeline_helpers.py # Verifica presupuestos 45/35/20, agrupación de diálogos e hilos
    └── test_moe_shapes.py       # Verifica conteo ~250M/~89M y forward/backward/KV-cache en PyTorch
```

---

## Principios de Modularidad
* **Separar datos de entrenamiento:** Los scripts en `data/` generan shards listos para leer rápido en GPU, evitando desperdiciar horas de Kaggle limpiando texto durante el entrenamiento.
* **Pruebas rápidas antes de entrenar:** Siempre correr `tests/` en CPU antes de lanzar un *Commit* largo en Kaggle para evitar descubrir un bug de dimensiones tras 2 horas de ejecución.
* **Configuración externa:** Cambios de tamaño del modelo o hiperparámetros viven en `configs/`, no hardcodeados dentro de `model/` o `train/`.
