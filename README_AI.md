# README_AI.md — Especificación Técnica del Modelo Tauro

Documento técnico de referencia rápida para la arquitectura, tokenización, formato de diálogo y entrenamiento de **Tauro**.

---

## 1. Perfil Técnico Implementado (`Tauro-250M-MoE`)

| Componente | Especificación Implementada (`configs/tauro_250m_moe.yaml`) | Justificación |
| :--- | :--- | :--- |
| **Nombre provisional** | Tauro (`tauro-250m-moe`) | — |
| **Idioma** | 100% Español (nativo) | Máxima eficiencia de vocabulario y parámetros |
| **Familia** | Decoder-only Transformer con bloques **MoE** (+ **Encoder Visual** en Fase 2) | Ligero en inferencia y capaz de especializar expertos |
| **Parámetros (Fase 1)** | **248.6M totales** / **89.3M activos por token (~36%)** | Corre rápido como modelo ~90M pero con capacidad repartida de 250M; ~135 MB en 4-bit |
| **Capas y dimensión** | `15` capas, `dim=768`, `tied embeddings` | Equilibrio óptimo para T4/P100 en Kaggle y ejecución móvil |
| **Configuración MoE** | `8` expertos SwiGLU (`expert_dim=768`), **Top-2 routing**, router `float32` + `aux_loss` | Activa ~1/3 del modelo por token y evita expertos muertos |
| **Atención y bloques** | **GQA** (`12` Q heads / `4` KV heads, `head_dim=64`), RoPE, RMSNorm | Reduce 3× la memoria KV-cache en teléfonos |
| **Contexto objetivo** | `2,048` tokens (arranque Fase 1 en `1,024`) | Suficiente para tokens de imagen + prompt + `<think>` + respuesta |
| **Vocabulario (Tokenizador)** | `16,384` tokens ByteLevel BPE (`tokenizers`, Rust backend) | Compacto para español + emojis; reduce peso de embeddings (~12.6M) |
| **Encoder Visual (Fase 2)** | Encoder ligero preentrenado con soporte OCR + Proyector MLP/Pixel-Shuffle | Evita entrenar lectura de letras desde cero absoluto |

---

## 2. Tokens Especiales y Formato de Conversación

### Tokens de Control Reservados
* `<|endoftext|>` — Fin de secuencia / documento.
* `<|system|>` — Instrucción opcional de estilo/personalidad.
* `<|user|>` — Inicio de turno del usuario.
* `<|assistant|>` — Inicio de turno del modelo Tauro.
* `<|image|>` — Marcador de posición donde se inyectan los embeddings del encoder visual.
* `<think>` y `</think>` — Delimitadores del razonamiento táctico breve.

### Formato Estándar de Entrada y Salida (Fase 3)
```text
<|user|>
<|image|>
Necesito una respuesta que tenga que ver con preguntarle a su hermana qué tan bien me la ligo.
<|assistant|>
<think>
El último mensaje en la captura dice que el usuario solo tiene cerebro para los videojuegos.
El usuario pide una respuesta en tono de carrilla/coqueteo mencionando a su hermana.
Conectar "cerebro" con habilidad para ligar en tono pícaro y breve.
</think>
¿Ah, sí? Pregúntale a tu hermana qué tan buen cerebro tengo para coquetear con ella.
<|endoftext|>
```

---

## 3. Fases de Entrenamiento y Mezcla de Datos

### Etapa 1 — Preentrenamiento en Español Natural (Solo Texto)
* **Objetivo:** Lenguaje español impecable (gramática, coherencia) + registro coloquial real + cero tono robótico.
* **Proporción inicial sugerida:**
  * `45%` Diálogo coloquial y guiones/subtítulos en español (**OpenSubtitles es**).
  * `35%` Texto web limpio en español (**FineWeb-2 `spa_Latn`** / **CulturaX `es`**).
  * `20%` Conversaciones multi-turno en español (**OASST2 es**, **WildChat/ShareGPT es** filtrados contra frases robóticas).
* **Pérdida:** Cross-Entropy estándar + Auxiliary Load Balancing Loss para que todos los expertos del MoE aprendan por igual.

### Etapa 2 — Alineación Multimodal (Visión + Capturas)
* **Objetivo:** Conectar el encoder visual con Tauro mediante proyector, usando capturas sintéticas de chat en español + OCR + imágenes generales/memes.

### Etapa 3 — SFT de `<think>` y Estilo + Ajuste de Preferencia
* **Objetivo:** Razonamiento breve en `<think>...</think>` y respuestas naturales/picantes sin negativas innecesarias.

---

## 4. Notas de Precisión para Kaggle
* **GPU T4 x2:** Usar `torch.float16` con `GradScaler` (la T4 no soporta `bfloat16` nativo acelerado en hardware).
* **GPU P100:** También usar `float16` / `fp32` según estabilidad del router MoE (mantener el cálculo del router/softmax de MoE en `float32` para evitar inestabilidad numérica).
