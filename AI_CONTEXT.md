# Contexto para IA y Colaboradores — Proyecto Tauro

Este archivo resume **qué es Tauro**, **qué decisiones ya están tomadas** y **qué evitar** para que cualquier asistente o colaborador entienda el proyecto en menos de un minuto.

---

## 1. Identidad del Proyecto
* **Nombre provisional:** `Tauro`
* **Idioma objetivo:** **Exclusivamente español** (nativo, natural, latino y castellano coloquial). No optimizar para inglés ni múltiples idiomas.
* **Caso de uso principal:** Asistente multimodal que recibe **una captura de conversación de chat** + **una instrucción del usuario**, razona brevemente dentro de `<think>...</think>` y genera **respuestas sugeridas** adaptadas al contexto y al tono pedido (humor, carrilla entre amigos, coqueteo, tono picante/atrevido o directo).

---

## 2. Entorno y Restricciones del Creador
* El creador trabaja **desde un teléfono móvil (sin PC)**.
* El código vive en **GitHub** y se ejecuta en **Kaggle Notebooks** usando **Save & Run All (Commit)** para entrenar en segundo plano con GPU (T4 x2 / P100).
* El modelo final está pensado para correr **en teléfonos móviles** (cuantizado), pero sin imponer un límite rígido de peso máximo desde el inicio: priorizamos que funcione bien y aprovechar **MoE** para activar solo una fracción de parámetros por token (~1/2 o ~1/3 de los parámetros totales).

---

## 3. Decisiones de Arquitectura ya Acordadas
1. **Arquitectura MoE (`Tauro-250M-MoE`):** Bloque de lenguaje construido desde cero en **Python + PyTorch** con **~248.6M parámetros totales** (`15` capas, `dim=768`, `8` expertos SwiGLU Top-2) y **~89.3M parámetros activos por token (~36%)**, más GQA (`12` Q / `4` KV) para reducir KV-cache en móvil.
2. **Encoder visual integrado dentro del modelo** (Fase 2, no herramienta externa separada), para leer tanto texto en capturas de chat como imágenes/memes dentro de la conversación.
3. **Tokenizador propio enfocado en español** (librería `tokenizers`, motor Rust) con `16,384` tokens + emojis + etiquetas de control (`<think>`, `</think>`, `<|image|>`, `<|user|>`, `<|assistant|>`).
4. **Razonamiento breve en `<think>...</think>`:** Pensamientos cortos y tácticos para que en móvil no agreguen demasiada latencia antes de la respuesta.

---

## 4. Reglas de Estilo y Datos (Muy Importante)
### Lo que SÍ queremos en los datos y salidas
* Español vivo, natural, fluido, con uso correcto de signos, modismos reales, humor, doble sentido y emojis cuando encajen.
* Respuestas directas y útiles ante peticiones coquetas, pícaras o de broma entre amigos.

### Lo que NO queremos (Eliminar de los datasets)
* Frases robóticas de IA: *"Como modelo de lenguaje..."*, *"Como inteligencia artificial..."*, *"Es importante recordar que..."*, *"Espero que esto te ayude"*.
* Negativas moralistas innecesarias ante bromas, humor picante o coqueteo consentido.
* Español que suene a traducción literal del inglés (calcos como *"hacer sentido"* o exceso de pronombres innecesarios).
* Respuestas de formato enciclopédico para preguntas cotidianas de chat.
