# Roadmap — Proyecto Tauro

Este plan divide la construcción de **Tauro** en fases progresivas para entrenar en **Kaggle (30h/semana de GPU gratuita)** sin saturar el modelo ni desperdiciar horas de cómputo.

---

## Fase 0: Infraestructura y Tokenizador Nativo en Español
- [x] Configurar scripts y notebooks listos para GitHub + Kaggle (`01_prepare_data_and_tok.ipynb` y `02_train_tauro_stage1.ipynb`).
- [x] Implementar guardado automático y rotación de checkpoints (`train/checkpoint_utils.py`).
- [x] Implementar entrenador del **tokenizador BPE nativo en español** (`tokenizer/train_tokenizer.py`, `16,384` tokens) y su validador (`tokenizer/test_tokenizer.py`).
- [x] Definir tokens especiales fijos: `<|user|>`, `<|assistant|>`, `<|image|>`, `<think>`, `</think>`, `<|endoftext|>`.

---

## Fase 1 (En Ejecución — Kaggle): Tauro-250M-MoE con Español Natural
**Meta:** Que **Tauro-250M-MoE** (~248.6M totales / ~89.3M activos) domine ortografía, gramática, modismos, humor, doble sentido y diálogo natural antes de ver imágenes.

### Datasets configurados (`configs/datasets_es.yaml`)
1. **Diálogo real y coloquial (45%):**
   - **OpenSubtitles (`es`)** vía OPUS en streaming (`v2024` con respaldo `v2018`), agrupado en bloques continuos de diálogo.
2. **Español limpio general (35%):**
   - `HuggingFaceFW/fineweb-2` (subconjunto `spa_Latn` en streaming).
3. **Conversaciones filtradas anti-robóticas (20%):**
   - `OpenAssistant/oasst2` (`lang == "es"`) + `allenai/WildChat-1M` (`language == "Spanish"`), filtrados con `data/clean_antislop.py`.

### Estado de código Fase 1
- [x] Arquitectura PyTorch (`model/config.py`, `model/attention.py`, `model/moe.py`, `model/tauro.py`).
- [x] Entrenador Kaggle fp16 + GradScaler + reanudación (`train/train_base_es.py`, `train/dataset.py`).
- [x] Evaluación de perplejidad y tono no robótico (`eval/eval_spanish.py`).
- [ ] Ejecutar Notebooks `01` y `02` en Kaggle GPU para obtener el checkpoint **Tauro-250M-Base-ES**.

---

## Fase 2: Integración del Encoder Visual y Lectura de Capturas
**Meta:** Que Tauro entienda tanto capturas de pantallas de chat como fotos o memes enviados dentro de la conversación.

### Estrategia
- Integrar un **encoder visual ligero preentrenado** (con buena capacidad de lectura de texto/OCR) conectado mediante un proyector (`MLP` + compresión espacial de tokens) al MoE de Tauro.
- **Generador sintético de capturas de chat en Python:** Generar entre 30,000 y 100,000 capturas simuladas de conversaciones (burbujas izquierda/derecha, modo claro/oscuro, emojis, horas, imágenes incrustadas) con diálogos en español. Esto le da al modelo precisión exacta para saber quién dijo el último mensaje.
- Complementar con datasets generales de imagen-texto y OCR adaptados al español (`TextVQA`, `PixMo`, `COCO` / `Flickr30k` en español).

---

## Fase 3: Razonamiento `<think>` y Personalidad Sin Filtros Rígidos
**Meta:** Especializar a Tauro en la tarea exacta: `[Captura] + [Petición] -> <think>análisis breve</think> [Respuesta]`.

### Estrategia
- **Dataset curado de escenarios reales:** Miles de ejemplos de chats con peticiones concretas (carrilla entre amigos, ligue, respuestas picantes, humor negro ligero, respuestas rápidas cortas).
- **`<think>` corto y táctico (15–60 tokens):** Enseñar al modelo a identificar rápido:
  1. Qué dijo la otra persona en el último mensaje.
  2. Qué quiere lograr el usuario según su prompt.
  3. Qué giro, doble sentido o tono usar en la respuesta.
- **Ajuste de preferencia (DPO / GRPO):** Premiar respuestas creativas, concisas y fieles al tono pedido, penalizando negativas innecesarias y bloques `<think>` infinitos.

---

## Fase 4: Empaquetado y Ejecución en Teléfono
- [ ] Exportar pesos finales y cuantizar a 4 bits (`GGUF` / `ONNX` / `ExecuTorch` según el runtime elegido para Android).
- [ ] Medir consumo real de RAM, velocidad (tokens/segundo) y calidad de lectura de capturas en celular.
