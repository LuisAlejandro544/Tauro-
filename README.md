# Tauro (Nombre Provisional)

**Tauro** es un proyecto para construir desde cero un modelo de lenguaje multimodal **nativamente en español**, basado en arquitectura **MoE (Mixture of Experts)** con **encoder visual integrado** y razonamiento breve mediante etiquetas `<think>...</think>`.

Su propósito principal es analizar **capturas de conversaciones de chat** junto con una instrucción del usuario, razonar brevemente el contexto, el tono y la intención, y sugerir respuestas naturales en español: con humor, ingenio, coqueteo o picardía, **sin respuestas robóticas ni sermones moralistas** (como *"Como modelo de lenguaje..."*).

---

## Objetivos del Proyecto

1. **100% nativo en español:** Todo el vocabulario del tokenizador (`16,384` tokens) y la capacidad del modelo se dedican al español real (coloquial, modismos, doble sentido y escritura cotidiana), sin desperdiciar parámetros en otros idiomas.
2. **Arquitectura Tauro-250M-MoE:** ~**248.6M parámetros totales** con **8 expertos por capa (Top-2)** que activan solo ~**89.3M parámetros por token (~36%)**, logrando velocidad ligera con capacidad repartida.
3. **Visión integrada (Fase 2):** Conectar un encoder visual dentro del propio modelo para leer capturas de chats, memes o fotos enviadas en la conversación.
4. **Razonamiento táctico (`<think>`):** Usar un bloque `<think>...</think>` corto para conectar lo que aparece en la captura con lo que pide el usuario antes de redactar la respuesta final.
5. **Flujo 100% desde el teléfono:** Entrenamiento en la nube mediante **GitHub + Kaggle Notebooks (`01_prepare_data_and_tok.ipynb` y `02_train_tauro_stage1.ipynb`)**.

---

## Cómo conectar GitHub con Kaggle desde el teléfono

1. Crea un repositorio en **GitHub** (público o privado) y sube estos archivos.
2. En **Kaggle** (`kaggle.com`), crea un nuevo Notebook y activa el acelerador **GPU T4 x2** (o **GPU P100**) en *Settings -> Accelerator* y activa **Internet ON**.
3. En la primera celda del notebook, clona tu repositorio:
   ```python
   !git clone https://github.com/TU_USUARIO/TU_REPO.git
   %cd TU_REPO
   ```
   *(Si el repo es privado, genera un **Fine-grained Personal Access Token** en GitHub con permiso de lectura y clónalo usando `https://TU_TOKEN@github.com/TU_USUARIO/TU_REPO.git`, guardando el token en **Kaggle Secrets**).*
4. Para entrenar **sin tener que tocar la pantalla del teléfono**, usa el botón **Save Version -> Save & Run All (Commit)**. Kaggle ejecutará el notebook en segundo plano hasta por 12 horas y guardará los archivos resultantes en la pestaña *Output*.
5. Cada vez que actualices código en GitHub, en Kaggle solo ejecutas `!git pull` (o relanzas el Commit).

---

## Documentación del Proyecto

* [`ROADMAP.md`](./ROADMAP.md) — Fases del proyecto, datasets de español y plan de entrenamiento.
* [`STRUCTURE.md`](./STRUCTURE.md) — Estructura modular recomendada para el código de entrenamiento.
* [`AI_CONTEXT.md`](./AI_CONTEXT.md) — Contexto base del proyecto, decisiones de diseño y reglas de estilo de datos.
* [`AGENTS.md`](./AGENTS.md) — Reglas para asistentes de IA y colaboradores que trabajen en este repositorio.
* [`README_AI.md`](./README_AI.md) — Ficha técnica de arquitectura, tokens especiales y formato de prompt de Tauro.
