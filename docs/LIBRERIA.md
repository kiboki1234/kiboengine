# Usar el motor en tu aplicación

KiboEngine ejecuta en un PC corriente modelos de IA más grandes que su memoria, con sus pesos originales, leyendo del SSD solo lo que necesita cada palabra. Con gpt-oss-20b, en un portátil con 16 GB de RAM y una RTX 3050 Ti, escribió 6,5 tokens por segundo en modo ultra. En respuestas cortas, con el modelo recién cargado y en modo normal, entre 2,3 y 3,2.

El motor funciona sin la ventana. Hay dos formas: como librería de Python, o como servidor local para cualquier lenguaje. Por ahora la librería solo admite modelos de texto.

## Instalar

```
pip install kiboengine
```

Funciona en Windows de 64 bits y en Linux, con Python 3.10 o posterior y un procesador con AVX2. En Linux también con ARM de 64 bits. No funciona en Mac.

Instala lo justo para los modelos de expertos (gpt-oss, Gemma 4 26B, OLMoE, Qwen3-MoE) y Loyal 6GB. No necesita PyTorch. Los modelos densos sin cuantizar sí: añade el extra `crear`.

Necesitas también la carpeta de un modelo. Sirve cualquiera que hayas descargado con la aplicación. También puedes bajarlo con la herramienta de Hugging Face (`pip install huggingface-hub`):

```
hf download openai/gpt-oss-20b --local-dir models/gpt-oss-20b --exclude "original/*" --exclude "metal/*"
```

## Librería de Python

```python
from kiboengine import Engine

with Engine("models/gpt-oss-20b") as engine:
    for text in engine.chat("Explícame qué es un agujero negro"):
        print(text, end="", flush=True)
```

**Conversaciones.** El motor no guarda el historial: pasa la lista completa en cada pregunta. Si continúa la anterior, normalmente solo lee lo nuevo.

```python
messages = [dict(role="system", content="Responde en una frase."), dict(role="user", content="¿Qué es un átomo?")]
reply = engine.chat(messages)
messages += [dict(role="assistant", content=reply.text), dict(role="user", content="¿Y una molécula?")]
print(engine.chat(messages))
```

`Engine(model, ...)`

| Opción | Por defecto | Qué hace |
|---|---|---|
| `context` | 32768 | Tokens que puede ocupar una conversación. Baja solo si no caben en la RAM |
| `pace` | `"normal"` | Cuánto del equipo usa: `"tranquilo"`, `"normal"` o `"ultra"` |
| `cache_dir` | ninguna | Carpeta donde guardar los textos largos ya leídos. Contiene datos de tus conversaciones |
| `low_priority` | `False` | Cede el procesador a los demás programas. Cambia la prioridad de todo tu proceso |
| `on_progress` | ninguna | Función que recibe el porcentaje mientras lee la entrada |

`engine.chat(messages, ...)`

| Opción | Por defecto | Qué hace |
|---|---|---|
| `max_tokens` | 4096 | Tokens que puede escribir, contando el razonamiento |
| `effort` | `"low"` | Cuánto razona antes: `"low"`, `"medium"` o `"high"` |
| `temperature` | 0 | Con 0 elige siempre la palabra más probable. Hasta 2 |
| `top_p` | 1 | Solo elige entre las palabras más probables que suman esta parte |
| `seed` | al azar | Con el mismo número, la misma elección |

La respuesta se recorre mientras se escribe. `reply.text` espera al final, `reply.thinking` da el razonamiento, `reply.pieces()` da los dos en orden y `reply.stats` las cifras. `engine.stop()` la detiene, también desde otro hilo.

**Una pregunta cada vez.** Si haces otra pregunta con una respuesta a medias, la anterior se corta. Si varios hilos usan el mismo motor, ponlos en cola. Un segundo motor en el mismo equipo duplica la memoria.

Hay un ejemplo completo en [ejemplos/conversar.py](https://github.com/kiboki1234/kiboengine/blob/main/ejemplos/conversar.py).

## Servidor local

Para programas en otros lenguajes, con el formato de la API de OpenAI:

```
kiboengine app --servidor --home CARPETA
```

Los modelos van en `CARPETA/models`. La dirección es `http://127.0.0.1:11500/v1` y solo acepta programas del mismo equipo. Admite `stream`, `max_tokens`, `reasoning_effort`, `temperature`, `top_p` y `seed`. Sin `temperature` usa 0.

## Lo que falta

- Herramientas (`tools`): el servidor las rechaza.
- Imágenes, vídeo y 3D desde la librería.
- La opción `stop` con textos de parada: el servidor no la tiene en cuenta.
- La librería no resume conversaciones largas como hace la aplicación: si no caben, da un error.

`Engine` y `Reply` son la parte que intentaremos no cambiar. El resto de los módulos puede cambiar en cualquier versión.
