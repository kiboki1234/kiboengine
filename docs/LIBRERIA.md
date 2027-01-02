# Usar el motor en tu aplicación

KiboEngine ejecuta en un PC corriente modelos de IA más grandes que su memoria, con sus pesos originales, leyendo del SSD solo lo que necesita cada palabra. Con gpt-oss-20b, en un portátil con 16 GB de RAM y una RTX 3050 Ti, escribió 6,5 tokens por segundo en modo ultra. En respuestas cortas, con el modelo recién cargado y en modo normal, entre 2,3 y 3,2.

El motor funciona sin la ventana. Hay dos formas: como librería de Python, o como servidor local para cualquier lenguaje. Por ahora la librería solo admite modelos de texto.

## Instalar

```
pip install kiboengine
```

Funciona en Windows de 64 bits y en Linux, con Python 3.10 o posterior y un procesador con AVX2. En Linux también con ARM de 64 bits. No funciona en Mac.

Instala lo justo para los modelos de expertos (gpt-oss, Gemma 4 26B, OLMoE, Qwen3-MoE) y Loyal 6GB. No necesita PyTorch. Los modelos densos sin cuantizar sí: añade el extra `crear`.

**Cualquier otro modelo de texto en GGUF** funciona con llama.cpp, repartido por KiboEngine. Instálalo una vez con `python -m kiboengine general --instalar` en Windows, o deja `llama-server` en el PATH en Linux. Después: `Engine("modelo.gguf")`. Para ver el reparto sin cargarlo: `python -m kiboengine general modelo.gguf`.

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
| `images` | ninguna | Imágenes para el último mensaje: rutas, bytes o imágenes de Pillow |
| `max_tokens` | 4096 | Tokens que puede escribir, contando el razonamiento |
| `effort` | `"low"` | Cuánto razona antes: `"low"`, `"medium"` o `"high"` |
| `temperature` | 0 | Con 0 elige siempre la palabra más probable. Hasta 2 |
| `top_p` | 1 | Solo elige entre las palabras más probables que suman esta parte |
| `seed` | al azar | Con el mismo número, la misma elección |

La respuesta se recorre mientras se escribe. `reply.text` espera al final, `reply.thinking` da el razonamiento, `reply.pieces()` da los dos en orden y `reply.stats` las cifras. `engine.stop()` la detiene, también desde otro hilo.

**Imágenes.** Funcionan con los modelos que tienen al lado su archivo `mmproj`, como Gemma 4 26B y Qwen 3.6 35B:

```python
with Engine("models/gemma-4-26B-A4B-it-qat-q4_0-gguf") as engine:
    print(engine.accepts_images)
    print(engine.chat("¿Qué dice este recibo?", images=["recibo.jpg"]))
```

`engine.run` acepta lo mismo. También valen dentro de los mensajes, en el formato de OpenAI (`image_url` con `data:image/…`), y así las recibe el servidor local. Con esos dos lo hace todo el núcleo propio. Con los demás modelos, la primera imagen de una conversación vuelve a cargar el modelo, porque la parte que ve la ejecuta llama.cpp. Necesita `pip install pillow`. Las direcciones de internet no se abren: guarda antes la imagen.

**Una pregunta cada vez.** Si haces otra pregunta con una respuesta a medias, la anterior se corta. Si varios hilos usan el mismo motor, ponlos en cola. Un segundo motor en el mismo equipo duplica la memoria.

Hay un ejemplo completo en [ejemplos/conversar.py](https://github.com/kiboki1234/kiboengine/blob/main/ejemplos/conversar.py).

### Muchas fotos o preguntas sueltas

`batch` lee varias juntas y da una respuesta por cada una, en orden:

```python
photos = ["1.jpg", "2.jpg", "3.jpg"]
for photo, answer in zip(photos, engine.batch("Lee el precio", images=photos, system="Responde solo con el número")):
    print(photo, answer.text)
```

- Cada pregunta es independiente: no ve a las demás ni continúa la conversación de `chat`.
- Las instrucciones comunes se leen una vez por tanda, y cada experto se trae del disco una vez para todas. Después las respuestas se escriben una tras otra.
- El motor elige cuántas caben sin quitar demasiada RAM. Se puede fijar con `at_once`.
- También acepta una lista de preguntas: `engine.batch(["¿Qué es un átomo?", "¿Qué es una célula?"])`.
- Los modelos que no usan el núcleo de expertos responden de una en una, con la misma función.

Con 20 fotos pequeñas en un portátil con RTX 3050 Ti de 4 GB y 16 GB de RAM, Qwen 3.6 35B pasó de 11,5 a 6,8 segundos por foto y Gemma 4 26B de 7,9 a 6,4, con las mismas 20 respuestas.

## Crear un agente

Un agente es el modelo más unas funciones que puede usar. El modelo pide una función, KiboEngine la ejecuta, le devuelve el resultado y sigue hasta responder.

```python
from kiboengine import Engine

def precio(producto: str) -> str:
    """Da el precio actual de un producto.

    producto: nombre del producto en singular
    """
    return consultar_mi_base_de_datos(producto)

with Engine("models/gpt-oss-20b") as engine:
    print(engine.run("¿Qué cuesta más, el café o el cacao?", tools=[precio]))
```

Cada función necesita **tipos y documentación**: es lo único que el modelo sabe de ella. Una línea `dato: explicación` describe ese dato. Se admiten `str`, `int`, `float`, `bool`, `list`, `dict`, `Literal` y `Optional`.

| Opción de `run` | Por defecto | Qué hace |
|---|---|---|
| `max_steps` | 10 | Veces que puede pedir herramientas antes de parar |
| `max_result` | 8000 | Letras de cada resultado que lee el modelo. El resto se recorta |
| `confirm` | ninguna | Función que recibe cada petición y dice si se ejecuta. Es obligatoria con las herramientas del kit que cambian algo |

También acepta las opciones de `chat`. Lo que devuelve se puede recorrer mientras escribe. `run.events()` da cada paso, `run.text` la respuesta, `run.calls` las herramientas usadas y `run.messages` la conversación, para continuarla. `run.limited` avisa si paró antes de terminar.

**Permisos.** Sin `confirm`, tus propias funciones se ejecutan siempre. Úsala si alguna función borra, envía o paga:

```python
def permiso(call):
    return input(f"¿Ejecutar {call.name} con {call.arguments}? (s/n) ") == "s"

engine.run("Envía el resumen a Marta", tools=[enviar_correo], confirm=permiso)
```

Lo que devuelve una función también lo lee el modelo. Si viene de una web o de un correo ajeno, alguien puede haber escrito ahí instrucciones para engañarlo. No juntes sin permisos una función que lee cosas de fuera con otra que borra, envía o paga.

Si una función falla, el modelo recibe el error y puede corregirse. Para ejecutar tú las herramientas, usa `engine.chat(mensajes, tools=[...])` y mira `reply.calls`.

**Qué modelos.** gpt-oss, Gemma 4 y Qwen. OLMoE no aprendió a usarlas y da un error. Cada paso obliga a leer y escribir más, así que un agente tarda varias veces lo que una respuesta.

Hay un ejemplo corto en [ejemplos/agente_carpeta.py](https://github.com/kiboki1234/kiboengine/blob/main/ejemplos/agente_carpeta.py).

## Herramientas ya hechas

```python
from kiboengine.kit import GUIA, archivos, calcular, en_terminal

tarea = [dict(role="system", content=GUIA), dict(role="user", content="Resume las notas de enero en resumen.md")]
engine.run(tarea, tools=[*archivos("D:/Notas", cambiar=True), calcular], confirm=en_terminal)
```

| Del kit | Herramientas | ¿Pide permiso? |
|---|---|---|
| `archivos(carpeta)` | Ver la carpeta, leer (texto, código, Word, Excel, PowerPoint y PDF) y buscar texto | No |
| `vista(carpeta)` | Mirar las fotos y capturas de la carpeta. Solo con un modelo que vea imágenes | No |
| `lector(carpeta, modelo)` | Leer fotos, capturas y PDF escaneados con [Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR). `modelo` es su carpeta | No |
| `archivos(carpeta, cambiar=True)` | Además: escribir, editar, mover y borrar | Sí |
| `datos(carpeta)` | Consultar con SQL un CSV, un Excel o una base SQLite, sin cambiarlos | No |
| `terminal(carpeta)` | Ejecutar órdenes y programas de Python | Sí, cada vez |
| `internet()` | Buscar y abrir páginas | Abrir un sitio nuevo, sí |
| `calcular`, `calcular_fecha` | Operaciones exactas, fechas y plazos | No |
| `plan()` | Lista de pasos en tareas largas | No |
| `notas(carpeta)` | Recordar datos entre conversaciones | Guardar, sí |
| `preguntar(función)` | Hacer una pregunta al usuario | No |
| `completo(carpeta)` | Todas las anteriores | Según cada una |

- Las de archivos y datos **no salen de la carpeta** que indiques. Lo que se edita o se borra deja una copia en `.kiboengine/copias`.
- `terminal` **no está encerrada**: una orden puede tocar todo lo que tú puedas tocar. Lee cada una antes de permitirla.
- `internet()` busca en Wikipedia. Para buscar en toda la web hace falta un servicio: una clave de Brave Search (`internet(brave="…")` o la variable `KIBO_BRAVE`) o un SearXNG propio (`searxng="…"` o `KIBO_SEARXNG`). No abre direcciones de tu red local.
- Para leer PDF, Excel e imágenes: `pip install "kiboengine[agentes]"`.
- `lector` trabaja en un proceso aparte y tarda cerca de un minuto por página. Puede equivocarse con letra muy pequeña: comprueba las cifras. Para usarlo sin agentes: `python -m kiboengine.ocr CARPETA_DEL_MODELO documento.pdf --pagina 1`.
- Da a cada agente solo las que necesita. Con todas, el modelo lee entre 1.300 y 2.300 tokens antes de empezar y elige peor.

**Herramientas de otros, con MCP.** Hay servidores MCP para GitHub, bases de datos, calendarios y muchos otros programas:

```python
from kiboengine.kit import Mcp

with Mcp("npx", "-y", "@modelcontextprotocol/server-memory") as mcp:
    engine.run("…", tools=mcp.tools, confirm=en_terminal)
```

Un servidor MCP se ejecuta en tu equipo con tus permisos: usa solo los de quien te fíes. Todas sus herramientas piden permiso, salvo las que indiques en `libres=[…]`.

## Un agente en la terminal

```
kiboengine agente models/gpt-oss-20b --carpeta D:/Proyecto
```

Trae todas las herramientas, muestra cada paso y pregunta antes de cambiar algo. Con `--solo-leer` no puede cambiar nada, con `--tarea "…"` hace una sola cosa y termina, y con `--mcp "orden"` añade un servidor.

## Servidor local

Para programas en otros lenguajes, con el formato de la API de OpenAI:

```
kiboengine app --servidor --home CARPETA
```

Los modelos van en `CARPETA/models`. La dirección es `http://127.0.0.1:11500/v1` y solo acepta programas del mismo equipo. Admite `stream`, `max_tokens`, `reasoning_effort`, `temperature`, `top_p`, `seed` y `tools`. Con `tools`, tu programa ejecuta lo que pida el modelo y envía el resultado, igual que con OpenAI. Sin `temperature` usa 0.

## Lo que falta

- Servidores MCP remotos, por HTTP. Solo se admiten los que se abren en el mismo equipo.
- Manejar un navegador.
- Leer varias preguntas juntas con modelos densos: `batch` las responde de una en una.
- Obligar al modelo a usar una herramienta: el servidor solo admite `tool_choice` con `auto` o `none`.
- Imágenes, vídeo y 3D desde la librería.
- La opción `stop` con textos de parada: el servidor no la tiene en cuenta.
- La librería no resume conversaciones largas como hace la aplicación: si no caben, da un error.

`Engine`, `Reply`, `Answer`, `Run` y `Call` son la parte que intentaremos no cambiar. El resto de los módulos puede cambiar en cualquier versión.

## Voz

```python
from kiboengine.sonido import Speaker, listener
from kiboengine.voz import load_wav

with Speaker("modelos/kokoro-multi-lang-v1_0") as voz:
    print(voz.voices)
    voz.save("Hola, el pedido llega a las 10:30.", "aviso.wav", speed=1.1)

with listener("modelos/whisper-small") as oido:
    idioma, partes = oido.transcribe(load_wav("aviso.wav"), "es")
```

`listener` usa el núcleo propio con Whisper en SafeTensors y sherpa-onnx con los demás. Para hablar, o para escuchar con otros modelos, instala `kiboengine[voz]`. Las voces de Piper y Kokoro leen español sin nada más; en otros idiomas necesitan eSpeak NG.

El servidor responde en `/v1/audio/speech` con `model`, `input`, `voice` y `speed`, y devuelve un WAV.
