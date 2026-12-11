# AGENTS.md — Reglas de Trabajo para Agentes y Colaboradores

Si estás asistiendo en el desarrollo del proyecto **Tauro**, sigue estas reglas en todo momento:

---

## 1. Prioridad Actual
* **No saltarse etapas:** Primero validar en Kaggle **Fase 0 (Tokenizador 16k en español)** y **Fase 1 (`Tauro-250M-MoE` en español natural y libre de tono robótico)** con los notebooks `01` y `02`.
* No introducir complejidad de Fase 2/3 en el entrenamiento base hasta validar con `eval/eval_spanish.py` que el modelo habla español natural y estable.

---

## 2. Entorno Móvil + GitHub + Kaggle
* **Todo debe poder ejecutarse sin PC:** Los scripts deben funcionar directo desde un notebook de Kaggle clonado desde GitHub, sin requerir instalación manual compleja ni interfaz de escritorio.
* **Resiliencia ante límites de sesión (Kaggle ~12h):**
  * Todo script de entrenamiento debe guardar checkpoints periódicamente (`--resume auto`) y rotar archivos antiguos (`keep_last_checkpoints: 3`) para no llenar los ~20 GB de `/kaggle/working/`.
  * Manejar correctamente rutas de solo lectura (`/kaggle/input/`) y escritura (`/kaggle/working/`).
* **Pruebas baratas primero:** Antes de proponer entrenar por horas, correr `python3 -m unittest discover -s tests -v` y `python3 -m train.train_base_es --dry-run` para validar shapes, pérdida (`loss`) y tokenización.

---

## 3. Estándares de Código
* **Modularidad estricta:** No mezclar descarga de datos, definición de arquitectura, loop de entrenamiento y evaluación en un solo script gigante.
* **Explicación en cada archivo:** Cada archivo de código debe incluir un encabezado y comentarios claros en español explicando **para qué sirve su lógica**, evitando código críptico.
* **Dependencias limpias y licencias seguras:** Usar librerías estándar del ecosistema (`torch`, `tokenizers`, `datasets`, `safetensors`, `pillow`, `pyyaml`) con licencias permisivas (MIT / Apache-2.0 / BSD). Evitar dependencias con licencias virales (GPL/AGPL) que obliguen a abrir proyectos derivados si el usuario decide distribuir su app aparte.
* **Sin marcas registradas en nombres de archivos o código:** Referirse de forma genérica a *"capturas de chat"* o *"mensajería"* en nombres de archivos, clases y datos sintéticos.

---

## 4. Estándares de Curación de Datos (Anti-Robótico)
* Todo dataset externo incorporado en `data/` debe pasar por `clean_antislop.py` antes de guardarse en shards.
* Verificar explícitamente que:
  * Se filtre spam, HTML roto, texto en otros idiomas mezclados y repeticiones infinitas.
  * Se eliminen respuestas tipo *"como modelo de lenguaje"* o negativas moralistas en conversaciones cotidianas/picantes.
  * Se conserve la ortografía correcta del español (tildes, `ñ`, signos `¿?` `¡!` cuando corresponda al registro, además de escritura coloquial realista en chats).
