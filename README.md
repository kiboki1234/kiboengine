# KiboEngine

Ejecuta en tu PC modelos de IA más grandes que tu memoria: conversación, voz en los dos sentidos, imágenes, vídeo y 3D, sin enviar nada a internet.

**[Página web](https://kiboki1234.github.io/kiboengine/)** · **[Descargar](https://github.com/kiboki1234/kiboengine/releases)** · **[Informe](https://kiboki1234.github.io/kiboengine/informe.html)** · **[Librería en PyPI](https://pypi.org/project/kiboengine/)**

![Ventana de KiboEngine](imagenes/conversar.png)

El motor deja los pesos en el SSD y lee en cada palabra solo los que esa palabra usa. En un portátil con 16 GB de RAM y una RTX 3050 Ti de 4 GB:

| Qué | Resultado |
|---|---|
| gpt-oss-120b, 65 GB, pesos publicados, con 9 o 10 GB copiados en un segundo SSD | Entre 2,2 y 2,5 tokens/s con 5,3 a 7 GiB de RAM |
| gpt-oss-120b, con un solo SSD | Entre 1,8 y 2 tokens/s con 7 a 8,3 GiB de RAM |
| Gemma 4 26B, los pesos de 4 bits de Google, modo normal | Entre 9,6 y 10,5 tokens/s con unos 6 GiB de RAM |
| Gemma 4 26B, modo ultra | Entre 14,8 y 16,4 tokens/s desde la versión 0.34. Antes, entre 10,8 y 12,2 con unos 7,4 GiB de RAM |
| Loyal 6GB (Qwen3.8 27B con pesos de tres valores), modo ultra | 6,9 tokens/s con 3,9 GiB de RAM y 2,9 GiB de vídeo. llama.cpp, 3,4 |
| gpt-oss-20b, modo ultra | 6,5 tokens/s con 6,9 GiB de RAM |
| Qwen3 30B en GGUF de 4 bits, 18,6 GB | Entre 4 y 6,6 tokens/s con 1,7 a 6 GiB de RAM, según la que haya libre. En modo ultra, entre 5,7 y 7,6 |
| Qwen3-Next 80B en GGUF de 4 bits, 48 GB, con llama.cpp repartido por KiboEngine | Unos 3 tokens/s en modo ultra |
| Qwen 3.6 35B, 22 GB, modo ultra | Entre 11,9 y 13,2 tokens/s desde la versión 0.34. En otra sesión, con la 0.33, unos 7,3, y llama.cpp, 4,1 |
| Qwen 3.6 35B leyendo una foto de 900 × 600 y respondiendo una línea | 20 s. Con llama.cpp, 107 |
| GLM-4.7-Flash, 18 GB, con llama.cpp | Entre 5 y 8 tokens/s |
| OLMoE 1B-7B | 5,9 tokens/s con 6,3 GiB de RAM |
| Pasar a texto 70 segundos de voz con Whisper, sin tarjeta | 2,8 s con el básico y 9,8 s con el pequeño, que acierta más |
| Leer una página fotografiada o escaneada con Unlimited-OCR | Entre 47 y 52 s una factura con una tabla |
| Qwen 3.6 35B leyendo un texto de 2.400 tokens, modo ultra | 15,6 s desde la versión 0.35. Antes, 20,6 |
| Leer un texto de 4.000 tokens | 50 s con Gemma, 28 con gpt-oss-20b, 54 con gpt-oss-120b. Entre 7 y 22 s si ya se había leído |
| Vídeo de 5 s a 832×480 con Wan 2.2 A14B | 19 minutos con 2,8 GiB de RAM |
| Modelo 3D con color a partir de una imagen, con TripoSG | 187 segundos |

La velocidad depende de la RAM libre: con menos memoria disponible, gpt-oss-120b escribió entre 1,9 y 2 tokens/s, y Gemma, 7,8. Dentro de un agente, con conversaciones más largas, Gemma dio entre 5,1 y 5,9. Las conversaciones que ya no caben se resumen solas en un grafo de datos, sin borrar el texto original.

Son medidas de una o dos ejecuciones en un solo equipo. Más abajo están los [requisitos](#qué-necesitas-para-usarlo) y la [investigación](#investigación).

## Qué motor ejecuta cada modelo

KiboEngine no lo calcula todo con código propio. Usa cuatro caminos:

| Modelos | Quién calcula | Qué pone KiboEngine |
|---|---|---|
| Gemma 4, Qwen 3.5 y 3.6 con expertos, gpt-oss, Qwen3 con expertos, OLMoE, Loyal, Unlimited-OCR y Whisper | Su motor propio | Todo |
| Las demás familias de texto en GGUF | [llama.cpp](https://github.com/ggml-org/llama.cpp), de licencia MIT | El reparto entre tarjeta, RAM y disco, los límites de memoria y la aplicación |
| Texto a voz y los demás modelos de audio, en ONNX | [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), de licencia Apache 2.0 | El corte y el volumen del audio, los números y la pronunciación del español, y la aplicación |
| Modelos sin expertos y sin comprimir, imágenes, vídeo y 3D | PyTorch | La carga por bloques, para que quepan en poca memoria |

**Por qué dos motores de texto.** llama.cpp rinde mejor cuando el modelo cabe en la memoria. KiboEngine parte de lo contrario: el modelo no cabe. Por eso su motor lee del disco varios expertos a la vez, guarda en la RAM los que más se usan y se adelanta a los que harán falta. Escribir una ficha propia lleva trabajo y solo compensa donde gana. En lo demás, llama.cpp conoce casi todas las familias y es excelente.

**Qué está probado.** Con llama.cpp se han medido tres familias en un PC real: GLM-4.7-Flash, Qwen 3.6 y Qwen3-Next. La versión que usamos reconoce unas 190 arquitecturas, no todas para conversar, y no se han probado una a una.

**Quién gana.** Depende. Con Qwen3 30B, el motor propio contesta antes las preguntas cortas, y llama.cpp bien repartido lee mejor los textos largos. Las cifras están en [la comparación](#velocidad-al-escribir).

## Qué necesitas para usarlo

Para la versión 0.36.1, en un PC con Windows. También hay una [versión experimental para Linux](docs/LINUX.md).

| | Mínimo | Recomendado |
|---|---|---|
| Sistema | Windows 10 u 11 de 64 bits | Windows 11 |
| Procesador | x86-64 con AVX2 | 8 núcleos |
| RAM | 8 GB, solo con algunos modelos | 16 GB o más |
| Disco | SSD con sitio para el modelo | SSD NVMe. Un segundo SSD interno ayuda con los modelos que no caben en la RAM |
| Tarjeta | Ninguna para conversar | NVIDIA de 4 GB o más. Es obligatoria para imágenes y vídeo |
| Programa | 0,4 GB | |
| Internet | Solo para descargar modelos y componentes | |

No hacen falta Python, CUDA ni permisos de administrador. Las tarjetas AMD e Intel solo se usan con los modelos que ejecuta llama.cpp, y no se han probado. Todo se ha probado en un solo equipo de 16 GB: los mínimos son los que comprueba la aplicación, no equipos medidos.

**Qué pide cada modelo:**

| Modelo | Para qué | Descarga | RAM del PC desde | Tarjeta |
|---|---|---|---|---|
| Gemma 4 26B | Conversar. El más rápido | 14,5 GB | 8 GB | Opcional |
| gpt-oss-20b | Conversar | 13,8 GB | 8 GB | Opcional |
| Qwen3 30B, 4 bits | Conversar | 18,6 GB | 8 GB justos, mejor 16 | Opcional |
| Qwen3 Coder 30B, 4 bits | Programar. Todavía sin medir | 18,6 GB | 8 GB justos, mejor 16 | Opcional |
| Unlimited-OCR | Leer fotos y PDF escaneados, con un agente | 6,7 GB | 8 GB | Opcional |
| Otros modelos de texto en GGUF | Lo que sepa hacer cada uno, con llama.cpp repartido por KiboEngine | Según el modelo | Que quepa entre RAM y tarjeta, salvo los de expertos | Opcional |
| OLMoE 7B | Conversar, mejor en inglés | 13,8 GB | 8 GB | Opcional |
| Loyal 6GB | Conversar | 6,2 GB | 12 GB | Opcional |
| gpt-oss-120b | Conversar. El más capaz | 65,3 GB | 8 GB justos, mejor 16 | Opcional |
| Qwen-Image 2512 | Imágenes | 58,6 GB | 8 GB | NVIDIA de 4 GB |
| Wan 2.2 A14B | Vídeo | 72,8 GB | 8 GB | NVIDIA de 4 GB |
| TripoSG y Hunyuan3D-2mv | 3D | 8 y 5 GB | 8 GB, mejor 12 | Muy recomendable: sin ella puede tardar horas |

Imágenes, vídeo, 3D y los modelos sin expertos usan además PyTorch. La aplicación lo descarga con un botón: unos 2,5 GB, que ocupan 4,7. Para eso se recomienda el controlador de NVIDIA 551.61 o posterior, y el 572.61 con las tarjetas RTX 50.

Hunyuan3D-2mv tiene una licencia propia que no permite usarlo en la Unión Europea, el Reino Unido ni Corea del Sur.

## Instalar y empezar

1. Descarga el instalador más reciente desde [Releases](https://github.com/kiboki1234/kiboengine/releases) y ábrelo. Si el último es anterior al 0.31.0, todavía no incluye la voz ni la búsqueda de modelos. El programa no está firmado, así que Windows puede mostrar un aviso.
2. Elige en qué carpeta guardar los modelos. Mejor en el SSD más rápido.
3. En **Biblioteca**, descarga un modelo. La aplicación dice cuáles van bien en tu PC. Gemma 4 26B es un buen comienzo.
4. En **Texto**, escribe tu primera pregunta. Con un portátil, conecta el cargador.
5. Si quieres afinarlo, abre **Ajustes**, **Motor**, y pulsa **Medir este equipo**.

**En Linux** hay una versión experimental en un solo archivo AppImage. Falta probarla con tarjetas reales y buscamos quien la mejore: [cómo abrirla y cómo ayudar](docs/LINUX.md).

### En tu propia aplicación

El motor también es una librería de Python, para Windows y Linux. No necesita PyTorch:

```
pip install kiboengine
```

```python
from kiboengine import Engine

with Engine("models/gpt-oss-20b") as engine:
    for text in engine.chat("Explícame qué es un agujero negro"):
        print(text, end="", flush=True)
```

Con un modelo que vea imágenes, como Gemma 4 26B o Qwen 3.6 35B, se le pueden enseñar: `engine.chat("¿Qué ves?", images=["foto.jpg"])`. Esos dos las miran y las leen con el núcleo propio; los demás, con llama.cpp. Para muchas fotos o preguntas sueltas, `engine.batch("Lee el precio", images=fotos)` las lee varias a la vez.

También crea agentes: el modelo lee archivos, consulta tablas, ejecuta código o busca en Wikipedia, y pide permiso antes de cambiar algo. Admite herramientas de otros programas con MCP.

```
kiboengine agente models/gpt-oss-20b --carpeta CARPETA
```

El modelo se descarga aparte. Todo está en [docs/LIBRERIA.md](docs/LIBRERIA.md).

<details>
<summary>Desde el código</summary>

Con Python 3.10 o posterior de 64 bits:

```
git clone https://github.com/kiboki1234/kiboengine
cd kiboengine
python -m venv .venv
.venv\Scripts\pip install -e ".[app]"
```

Con eso ya se puede conversar con los modelos de expertos. Abre `KiboEngine.cmd`, o ejecuta `python -m kiboengine`. Para imágenes, vídeo, 3D y modelos densos hace falta además PyTorch:

```
.venv\Scripts\pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\pip install -e ".[app,crear]"
```

</details>

## Investigación

Resumen del informe del 29 de diciembre de 2026. El completo, con el método, todas las tablas, 57 referencias y los datos de cada gráfico, está en el apartado **Investigación** de la aplicación. No tiene revisión por pares.

### Las cuatro preguntas

| Pregunta | Respuesta corta |
|---|---|
| ¿Qué limita la velocidad? | Si el modelo no cabe en memoria, lo que se lee del disco. Si cabe, el cálculo |
| ¿Se puede acelerar sin cambiar la respuesta? | Sí en los modelos de expertos comprobados. No en Loyal 6GB, donde a veces cambia una palabra |
| ¿Cuánta RAM hace falta como mínimo? | Menos de 200 KB de memoria de trabajo con KiboMicro, a cambio de decenas de segundos por token |
| ¿Y con textos y conversaciones largas? | Leer 4.000 tokens tarda entre 2,6 y 4,7 veces menos que antes. Lo que ya no cabe se resume sin borrar el original |

Un token es una palabra corta o parte de una larga.

### Cómo funciona

Un modelo de expertos tiene muchos bloques de pesos y usa unos pocos en cada token. El motor deja los pesos en el SSD, lee los que hacen falta, adelanta los probables y guarda en RAM y en la tarjeta los más usados. Las familias en GGUF que el núcleo propio no conoce las ejecuta llama.cpp, con el reparto que decide KiboEngine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/arch-oscuro.png">
  <img alt="Arquitectura de KiboEngine: la pregunta, el reparto, los cuatro motores (núcleo propio, llama.cpp, PyTorch y sherpa-onnx) y el recorrido de cada token en el núcleo propio" src="imagenes/informe/arch-claro.png" width="720">
</picture>

### Velocidad al escribir

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/now-oscuro.png">
  <img alt="Tokens por segundo de cada modelo: Gemma 10,5; Loyal 6,6 y 6,9; gpt-oss-20b 5,9 y 6,5; OLMoE 5,9; gpt-oss-120b 2,2" src="imagenes/informe/now-claro.png" width="720">
</picture>

*Medido el 25 de diciembre, una ejecución por barra. El 27, con menos RAM disponible, todos fueron más lentos: Gemma, 7,3; gpt-oss-20b, 5,6; gpt-oss-120b, entre 1,9 y 2.*

Frente a llama.cpp, con el mismo archivo y la misma pregunta:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/rivals-oscuro.png">
  <img alt="KiboEngine y llama.cpp con Gemma 4 26B y Loyal 6GB" src="imagenes/informe/rivals-claro.png" width="720">
</picture>

*Una ejecución de cada uno, el 25 de diciembre de 2026. Puede haber ajustes mejores de llama.cpp: su caché de expertos en la tarjeta no se usó con Gemma.*

Con Qwen3 30B en GGUF Q4_K_M, el 28 de diciembre, una ejecución de cada uno:

| Motor | Empezar a responder una pregunta corta | Escribir | Leer 2.761 tokens | Escribir después |
|---|---|---|---|---|
| KiboEngine, motor propio, modo ultra | 5,6 s | 7,6 tokens/s | 42 s | 4,6 tokens/s |
| llama.cpp con el reparto de KiboEngine | 6,7 s | 5,4 tokens/s | 23 s | 6,0 tokens/s |
| llama.cpp con sus valores de fábrica | 35,0 s | 6,5 tokens/s | 264 s | 7,5 tokens/s |

El motor propio responde antes las preguntas cortas y llama.cpp, bien repartido, los textos largos.

Con familias que solo ejecuta llama.cpp, una ejecución de cada una en el mismo equipo de 16 GB. El total es leer unos 2.800 tokens y escribir unos 100:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/gguf-oscuro.png">
  <img alt="Segundos en leer y contestar con llama.cpp, sin indicaciones y con el reparto de KiboEngine: GLM-4.7-Flash de 342 a 38, Qwen 3.6 35B de 385 a 36, Qwen3-Next 80B de 965 a 117" src="imagenes/informe/gguf-claro.png" width="720">
</picture>

| Modelo | Con el reparto de KiboEngine | Con los valores de fábrica |
|---|---|---|
| GLM-4.7-Flash, 18 GB | Escribe a 5,7 tokens/s. Total, 38 s | 5,5 tokens/s. Total, 342 s |
| Qwen 3.6 35B, 22 GB | 7,9 tokens/s. Total, 36 s | 5,6 tokens/s. Total, 385 s |
| Qwen3-Next 80B, 48 GB, modo ultra | 3,0 tokens/s. Total, 117 s | 2,1 tokens/s. Total, 965 s |

Las dos primeras se midieron antes de limitar la RAM. Con el límite del modo normal, Qwen 3.6 lee en 28 s y escribe a unos 7 tokens/s.

Con gpt-oss-120b, leer de dos discos a la vez subió la velocidad un 28 % y un 20 % en dos sesiones:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/disks-oscuro.png">
  <img alt="gpt-oss-120b con un disco y con dos" src="imagenes/informe/disks-claro.png" width="720">
</picture>

### Velocidad al leer

Al leer un texto, un experto traído del disco sirve para muchos tokens. Por eso conviene calcular por bloques en la tarjeta. Lo leído se guarda en el SSD y no se calcula dos veces.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/reading-oscuro.png">
  <img alt="Segundos para leer 4.000 tokens: Gemma de 232 a 50, gpt-oss-20b de 79 a 28, gpt-oss-120b de 139 a 54, OLMoE 19" src="imagenes/informe/reading-claro.png" width="720">
</picture>

*Una ejecución por barra. OLMoE no se pudo medir con la versión 0.22.*

### Texto a voz y otros modelos de audio

En **Audio > Texto a voz** se escribe un texto, se elige una voz y se guarda el resultado en WAV. En el catálogo hay voces de Supertonic, Kokoro y Piper.

Whisper se calcula en el núcleo propio. Las demás familias las calcula [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), en formato ONNX:

- **Hablan:** Supertonic, Kokoro, Piper, Kitten, Matcha y Pocket TTS.
- **Escuchan:** Parakeet y otros de NeMo, Canary, Moonshine, SenseVoice, Paraformer, Zipformer, Qwen3-ASR, Omnilingual y Whisper en ONNX. Otras familias se reconocen, pero no se han probado.

No sirven los modelos publicados solo para PyTorch, los que escuchan en directo ni ZipVoice.

```
pip install kiboengine[voz]
python -m kiboengine hablar CARPETA_DEL_MODELO "El pedido llega a las 10:30" --salida aviso.wav
```

### Voz a texto

Whisper escucha siempre 30 segundos, aunque se hable cuatro. El núcleo calcula solo el audio que hay y añade detrás el resultado, ya guardado, de escuchar silencio.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/voice-oscuro.png">
  <img alt="Segundos en pasar voz a texto con Whisper base, faster-whisper y KiboEngine: frase, 1,17 y 0,28; dictado, 1,57 y 0,66; charla de 69,5 segundos, 7,23 y 2,82" src="imagenes/informe/voice-claro.png" width="720">
</picture>

*Mediana de tres pasadas el 29 de diciembre, con cuatro hilos en una máquina virtual. Voz sintética, sin grabaciones reales.*

### Imágenes

Con Gemma 4 26B, el núcleo propio mira la imagen y la lee. La parte que ve ocupa 1,1 GB; se lee del SSD capa a capa y usa entre 78 y 128 MB de la tarjeta.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/sight-oscuro.png">
  <img alt="Segundos en leer una foto pequeña y contestar con Gemma 4 26B: llama.cpp 21,1; el núcleo lee y llama.cpp mira 12,1; el núcleo mira y lee 6,7" src="imagenes/informe/sight-claro.png" width="720">
</picture>

*Mediana de 48 fotos en modo Ultra, 29 y 30 de diciembre, con el modelo ya abierto. Las tres formas acertaron los 17 textos que se leían con claridad.*

Qwen 3.6 35B funciona igual desde la versión 0.33:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/qwen-oscuro.png">
  <img alt="Segundos en leer una imagen y contestar con Qwen 3.6, llama.cpp y el núcleo de KiboEngine: dibujo, 107 y 20; gráfico, 131 y 19; recibo, 204 y 30; foto pequeña, 25 y 11" src="imagenes/informe/qwen-claro.png" width="720">
</picture>

*Una ejecución de cada programa en modo Ultra, 30 de diciembre, con el modelo ya abierto.*

### Conversaciones largas

Cada chat dispone de hasta 32.768 tokens. Al llegar al 75 %, el modelo resume lo antiguo en un grafo de datos. El texto original queda entero, con un índice para buscar en él.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/long-oscuro.png">
  <img alt="Recorrido de una conversación larga: leer, recordar, resumir en un grafo y buscar" src="imagenes/informe/long-claro.png" width="720">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/compact-oscuro.png">
  <img alt="Tokens antes y después de compactar: 1.003 a 210 con Gemma y 989 a 137 con gpt-oss-20b" src="imagenes/informe/compact-claro.png" width="720">
</picture>

*Después de compactar, Gemma respondió bien 9 de 9 datos y gpt-oss-20b, 8 de 9. Es una sola conversación inventada.*

<details>
<summary>Más gráficos: bytes por token, historia de gpt-oss-120b, escritura entre versiones y energía</summary>

**Cuánto lee cada modelo por token.** Cuenta más que su tamaño en disco.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/cost-oscuro.png">
  <img alt="GB de expertos por token de cada modelo" src="imagenes/informe/cost-claro.png" width="720">
</picture>

**gpt-oss-120b, etapa a etapa.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/story-oscuro.png">
  <img alt="Velocidad de gpt-oss-120b en cada etapa del proyecto" src="imagenes/informe/story-claro.png" width="720">
</picture>

**Escribir, antes y después de los cambios en la lectura.** Donde hay dos ejecuciones, la barra es su media.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/writing-oscuro.png">
  <img alt="Tokens por segundo con la versión 0.22 y con la actual" src="imagenes/informe/writing-claro.png" width="720">
</picture>

**Gemma dentro de un agente, antes y después de corregir los fallos que la frenaban (versión 0.28).**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/agents-oscuro.png">
  <img alt="Tokens por segundo antes y después: Gemma en un agente de 3,7 a 5,5, Gemma con una pregunta corta de 5,7 a 7,8, gpt-oss-20b sin cambios en 4,2" src="imagenes/informe/agents-claro.png" width="720">
</picture>

**Energía por token, el 24 de diciembre.** Solo procesador y tarjeta.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="imagenes/informe/energy-oscuro.png">
  <img alt="Julios por token de cuatro modelos" src="imagenes/informe/energy-claro.png" width="720">
</picture>

</details>

### Limitaciones

- Todo se midió en un solo equipo, casi siempre con una ejecución por cifra. Diferencias de un 10 % pueden ser azar.
- No se han pasado pruebas estándar de calidad ni se ha comparado con Colibri, el programa más parecido.
- La memoria de conversaciones se probó con un solo chat, y Qwen-Image no se ha medido con el modelo real.
- El lector de documentos se probó con cinco páginas de ejemplo, no con fotos reales ni letra a mano. En letra pequeña falló 3 palabras de 124, una de ellas escrita en chino; con el modo de detalle, ninguna.
- La voz a texto se probó con tres audios de voz sintética en español, sin ruido ni varias personas.
- KiboMicro no se ha probado en una placa.

Los gráficos se crean con `python scripts/export_figures.py`, a partir de los mismos datos que el informe.

## Si tienes un segundo disco

Una copia de parte del modelo en otro SSD permite leer de los dos a la vez. La aplicación la prepara sola si compensa. Para hacerla a mano, conversa primero con el modelo, para saber qué expertos conviene copiar, y ejecuta:

```
python -m kiboengine.core.twin models/gpt-oss-120b E:/kibo --gb 15
```

Tiene que ser otro disco físico, no otra partición del mismo. Con gpt-oss-120b, la velocidad subió un 20 y un 28 % en dos sesiones.

## Ayuda a medirlo

Solo se ha medido en un PC. Si lo pruebas en otro, abre **Este PC**, pulsa **Medir mi PC** y comparte el informe. No incluye tu nombre, tus carpetas ni tus conversaciones.

## Documentación

| Documento | Contenido |
|---|---|
| [docs/APLICACION.md](docs/APLICACION.md) | La aplicación, cómo se adapta a cada equipo y la API local |
| [docs/LIBRERIA.md](docs/LIBRERIA.md) | Usar el motor en tu propia aplicación, sin la ventana |
| [docs/MOTOR.md](docs/MOTOR.md) | Piezas del motor y cómo añadir una familia de modelos |
| [docs/MODELOS3D.md](docs/MODELOS3D.md) | De una imagen a un modelo 3D |
| [micro/README.md](micro/README.md) | KiboMicro: gpt-oss completo con menos de 200 KB de RAM |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Cómo hacer un fork, probar tus cambios y proponerlos |
| [artifacts](artifacts) | Las medidas originales de los gráficos |

## Colaborar

Puedes hacer un fork, cambiar lo que quieras y proponerlo. Lo más útil ahora: medidas en otros equipos, tarjetas AMD e Intel, y más familias de modelos. Empieza por [CONTRIBUTING.md](CONTRIBUTING.md).

## Trabajos parecidos

Leer expertos desde el SSD no es una idea exclusiva de este proyecto. [Zorlo](https://scholarbro.com/p/489538-zorlo-running-large-mixture-of-experts-models-on-low-ram-pcs-by-strea) y [ExpertStream](https://github.com/arancool3000/expertstream) siguen el mismo enfoque. [Colibri](https://github.com/JustVugg/colibri) es el más parecido y admite más modelos y equipos. [Strata](https://github.com/niko1221/strata) reparte los expertos entre la tarjeta y la RAM, y es mucho más amplio. [llama.cpp](https://github.com/ggml-org/llama.cpp) es la referencia con la que se compara.

## Autores

Andres Espin, Claude Opus 5.6 y GPT Astra 3.6. Los dos últimos son modelos de IA.

## Licencia

[Apache 2.0](LICENSE). Copyright 2026 Andres Espin. En resumen:

- Puedes usarlo, modificarlo y distribuirlo, también en productos comerciales y de código cerrado.
- Si lo distribuyes, incluye la licencia y el archivo [NOTICE](NOTICE), y señala los archivos que hayas cambiado.
- Quien aporta código concede también el uso de sus patentes sobre ese código.
- No permite usar el nombre KiboEngine como marca propia, y se ofrece sin garantía.

Vale el texto de la licencia, no este resumen. Los modelos de IA y los programas de terceros tienen sus propias licencias: la aplicación muestra la de cada modelo antes de descargarlo, y `AVISOS.txt`, en la carpeta instalada, enumera los componentes.
