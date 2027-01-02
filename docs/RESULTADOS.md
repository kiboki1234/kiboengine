# Resultados e investigación

Resumen del [informe completo](https://kiboki1234.github.io/kiboengine/informe.html), que añade el método, todas las tablas, las referencias y lo que no funcionó. También está en el apartado **Investigación** de la aplicación. No tiene revisión por pares.

Las medidas son del 25 de diciembre de 2026 al 1 de enero de 2027, en un portátil con Ryzen 7 5800U, 16 GB de RAM y una RTX 3050 Ti de 4 GB.

## Todas las cifras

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

La velocidad depende de la RAM libre: con menos memoria disponible, gpt-oss-120b escribió entre 1,9 y 2 tokens/s, y Gemma, 7,8. Dentro de un agente, con conversaciones más largas, Gemma dio entre 5,1 y 5,9.

## Las cuatro preguntas

| Pregunta | Respuesta corta |
|---|---|
| ¿Qué limita la velocidad? | Si el modelo no cabe en memoria, lo que se lee del disco. Si cabe, el cálculo |
| ¿Se puede acelerar sin cambiar la respuesta? | Sí en los modelos de expertos comprobados. No en Loyal 6GB, donde a veces cambia una palabra |
| ¿Cuánta RAM hace falta como mínimo? | Menos de 200 KB de memoria de trabajo con KiboMicro, a cambio de decenas de segundos por token |
| ¿Y con textos y conversaciones largas? | Leer 4.000 tokens tarda entre 2,6 y 4,7 veces menos que antes. Lo que ya no cabe se resume sin borrar el original |

Un token es una palabra corta o parte de una larga.

## Cómo funciona

Un modelo de expertos tiene muchos bloques de pesos y usa unos pocos en cada token. El motor deja los pesos en el SSD, lee los que hacen falta, adelanta los probables y guarda en RAM y en la tarjeta los más usados. Las familias en GGUF que el núcleo propio no conoce las ejecuta llama.cpp, con el reparto que decide KiboEngine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/arch-oscuro.png">
  <img alt="Arquitectura de KiboEngine: la pregunta, el reparto, los cuatro motores (núcleo propio, llama.cpp, PyTorch y sherpa-onnx) y el recorrido de cada token en el núcleo propio" src="../imagenes/informe/arch-claro.png" width="720">
</picture>

## Velocidad al escribir

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/now-oscuro.png">
  <img alt="Tokens por segundo de cada modelo: Gemma 10,5; Loyal 6,6 y 6,9; gpt-oss-20b 5,9 y 6,5; OLMoE 5,9; gpt-oss-120b 2,2" src="../imagenes/informe/now-claro.png" width="720">
</picture>

*Medido el 25 de diciembre, una ejecución por barra. El 27, con menos RAM disponible, todos fueron más lentos: Gemma, 7,3; gpt-oss-20b, 5,6; gpt-oss-120b, entre 1,9 y 2.*

Frente a llama.cpp, con el mismo archivo y la misma pregunta:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/rivals-oscuro.png">
  <img alt="KiboEngine y llama.cpp con Gemma 4 26B y Loyal 6GB" src="../imagenes/informe/rivals-claro.png" width="720">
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
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/gguf-oscuro.png">
  <img alt="Segundos en leer y contestar con llama.cpp, sin indicaciones y con el reparto de KiboEngine: GLM-4.7-Flash de 342 a 38, Qwen 3.6 35B de 385 a 36, Qwen3-Next 80B de 965 a 117" src="../imagenes/informe/gguf-claro.png" width="720">
</picture>

| Modelo | Con el reparto de KiboEngine | Con los valores de fábrica |
|---|---|---|
| GLM-4.7-Flash, 18 GB | Escribe a 5,7 tokens/s. Total, 38 s | 5,5 tokens/s. Total, 342 s |
| Qwen 3.6 35B, 22 GB | 7,9 tokens/s. Total, 36 s | 5,6 tokens/s. Total, 385 s |
| Qwen3-Next 80B, 48 GB, modo ultra | 3,0 tokens/s. Total, 117 s | 2,1 tokens/s. Total, 965 s |

Las dos primeras se midieron antes de limitar la RAM. Con el límite del modo normal, Qwen 3.6 lee en 28 s y escribe a unos 7 tokens/s.

Con gpt-oss-120b, leer de dos discos a la vez subió la velocidad un 28 % y un 20 % en dos sesiones:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/disks-oscuro.png">
  <img alt="gpt-oss-120b con un disco y con dos" src="../imagenes/informe/disks-claro.png" width="720">
</picture>

## Velocidad al leer

Al leer un texto, un experto traído del disco sirve para muchos tokens. Por eso conviene calcular por bloques en la tarjeta. Lo leído se guarda en el SSD y no se calcula dos veces.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/reading-oscuro.png">
  <img alt="Segundos para leer 4.000 tokens: Gemma de 232 a 50, gpt-oss-20b de 79 a 28, gpt-oss-120b de 139 a 54, OLMoE 19" src="../imagenes/informe/reading-claro.png" width="720">
</picture>

*Una ejecución por barra. OLMoE no se pudo medir con la versión 0.22.*

## Texto a voz y otros modelos de audio

En **Audio > Texto a voz** se escribe un texto, se elige una voz y se guarda el resultado en WAV. En el catálogo hay voces de Supertonic, Kokoro y Piper.

Whisper se calcula en el núcleo propio. Las demás familias las calcula [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), en formato ONNX:

- **Hablan:** Supertonic, Kokoro, Piper, Kitten, Matcha y Pocket TTS.
- **Escuchan:** Parakeet y otros de NeMo, Canary, Moonshine, SenseVoice, Paraformer, Zipformer, Qwen3-ASR, Omnilingual y Whisper en ONNX. Otras familias se reconocen, pero no se han probado.

No sirven los modelos publicados solo para PyTorch, los que escuchan en directo ni ZipVoice.

```
pip install kiboengine[voz]
python -m kiboengine hablar CARPETA_DEL_MODELO "El pedido llega a las 10:30" --salida aviso.wav
```

## Voz a texto

Whisper escucha siempre 30 segundos, aunque se hable cuatro. El núcleo calcula solo el audio que hay y añade detrás el resultado, ya guardado, de escuchar silencio.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/voice-oscuro.png">
  <img alt="Segundos en pasar voz a texto con Whisper base, faster-whisper y KiboEngine: frase, 1,17 y 0,28; dictado, 1,57 y 0,66; charla de 69,5 segundos, 7,23 y 2,82" src="../imagenes/informe/voice-claro.png" width="720">
</picture>

*Mediana de tres pasadas el 29 de diciembre, con cuatro hilos en una máquina virtual. Voz sintética, sin grabaciones reales.*

## Imágenes

Con Gemma 4 26B, el núcleo propio mira la imagen y la lee. La parte que ve ocupa 1,1 GB; se lee del SSD capa a capa y usa entre 78 y 128 MB de la tarjeta.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/sight-oscuro.png">
  <img alt="Segundos en leer una foto pequeña y contestar con Gemma 4 26B: llama.cpp 21,1; el núcleo lee y llama.cpp mira 12,1; el núcleo mira y lee 6,7" src="../imagenes/informe/sight-claro.png" width="720">
</picture>

*Mediana de 48 fotos en modo Ultra, 29 y 30 de diciembre, con el modelo ya abierto. Las tres formas acertaron los 17 textos que se leían con claridad.*

Qwen 3.6 35B funciona igual desde la versión 0.33:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/qwen-oscuro.png">
  <img alt="Segundos en leer una imagen y contestar con Qwen 3.6, llama.cpp y el núcleo de KiboEngine: dibujo, 107 y 20; gráfico, 131 y 19; recibo, 204 y 30; foto pequeña, 25 y 11" src="../imagenes/informe/qwen-claro.png" width="720">
</picture>

*Una ejecución de cada programa en modo Ultra, 30 de diciembre, con el modelo ya abierto.*

## Conversaciones largas

Cada chat dispone de hasta 32.768 tokens. Al llegar al 75 %, el modelo resume lo antiguo en un grafo de datos. El texto original queda entero, con un índice para buscar en él.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/long-oscuro.png">
  <img alt="Recorrido de una conversación larga: leer, recordar, resumir en un grafo y buscar" src="../imagenes/informe/long-claro.png" width="720">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/compact-oscuro.png">
  <img alt="Tokens antes y después de compactar: 1.003 a 210 con Gemma y 989 a 137 con gpt-oss-20b" src="../imagenes/informe/compact-claro.png" width="720">
</picture>

*Después de compactar, Gemma respondió bien 9 de 9 datos y gpt-oss-20b, 8 de 9. Es una sola conversación inventada.*

<details>
<summary>Más gráficos: bytes por token, historia de gpt-oss-120b, escritura entre versiones y energía</summary>

**Cuánto lee cada modelo por token.** Cuenta más que su tamaño en disco.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/cost-oscuro.png">
  <img alt="GB de expertos por token de cada modelo" src="../imagenes/informe/cost-claro.png" width="720">
</picture>

**gpt-oss-120b, etapa a etapa.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/story-oscuro.png">
  <img alt="Velocidad de gpt-oss-120b en cada etapa del proyecto" src="../imagenes/informe/story-claro.png" width="720">
</picture>

**Escribir, antes y después de los cambios en la lectura.** Donde hay dos ejecuciones, la barra es su media.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/writing-oscuro.png">
  <img alt="Tokens por segundo con la versión 0.22 y con la actual" src="../imagenes/informe/writing-claro.png" width="720">
</picture>

**Gemma dentro de un agente, antes y después de corregir los fallos que la frenaban (versión 0.28).**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/agents-oscuro.png">
  <img alt="Tokens por segundo antes y después: Gemma en un agente de 3,7 a 5,5, Gemma con una pregunta corta de 5,7 a 7,8, gpt-oss-20b sin cambios en 4,2" src="../imagenes/informe/agents-claro.png" width="720">
</picture>

**Energía por token, el 24 de diciembre.** Solo procesador y tarjeta.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../imagenes/informe/energy-oscuro.png">
  <img alt="Julios por token de cuatro modelos" src="../imagenes/informe/energy-claro.png" width="720">
</picture>

</details>

## Limitaciones

- Todo se midió en un solo equipo, casi siempre con una ejecución por cifra. Diferencias de un 10 % pueden ser azar.
- No se han pasado pruebas estándar de calidad ni se ha comparado con Colibri, el programa más parecido.
- La memoria de conversaciones se probó con un solo chat, y Qwen-Image, con una sola imagen: 224 segundos para 1.328 × 1.328.
- El lector de documentos se probó con cinco páginas de ejemplo, no con fotos reales ni letra a mano. En letra pequeña falló 3 palabras de 124, una de ellas escrita en chino; con el modo de detalle, ninguna.
- La voz a texto se probó con tres audios de voz sintética en español, sin ruido ni varias personas.
- KiboMicro no se ha probado en una placa.
- La aplicación para Linux no se ha medido. Las cifras son de Windows.

Los gráficos se crean con `python scripts/export_figures.py`, a partir de los mismos datos que el informe.
