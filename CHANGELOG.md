# Cambios

## 0.36.1

- En Modelos 3D, elegir la foto de frente con un clic no hacía nada: solo funcionaba arrastrarla. Ya funcionan las dos formas.
- **Aplicación experimental para Linux**, en un solo archivo AppImage. Lleva Python, el motor de audio y llama.cpp. No se ha probado en un PC con tarjeta NVIDIA: [qué falta y cómo ayudar](docs/LINUX.md).
- En Linux: añadir la aplicación al menú, elegir y abrir carpetas con las ventanas del sistema, reconocer la tarjeta NVIDIA sin controlador, y avisar con las versiones del controlador para Linux. Sin tarjeta se descarga el PyTorch pequeño, no el de CUDA.
- En Linux, la velocidad del disco se mide sin la caché del sistema, que la inflaba. Los discos cifrados o con LVM ya no cuentan como discos distintos.
- `python -m kiboengine general --instalar` también descarga llama.cpp en Linux.

## 0.36.0

- **Texto a voz.** En Audio hay una pestaña que lee un texto y guarda el audio en WAV. Se empieza a oír antes de que termine. Bajo cada respuesta del chat aparece «Escuchar» si hay una voz instalada.
- **Muchas familias de modelos de audio.** Para hablar: Supertonic, Kokoro, las voces de Piper, Kitten, Matcha y Pocket TTS. Para escuchar, además de Whisper: Parakeet, Canary, Moonshine, SenseVoice, Paraformer, Qwen3-ASR, Omnilingual y otras. KiboEngine las reconoce por lo que el archivo lleva dentro. Las calcula sherpa-onnx; Whisper sigue en el núcleo propio.
- El español se convierte en sonidos con reglas propias: números, horas, fechas, unidades y siglas se leen como se dicen. Las voces de Piper y Kokoro en otros idiomas necesitan el programa eSpeak NG. Supertonic no lo necesita en ninguno.
- En el catálogo: Parakeet v3, Supertonic 3, Kokoro y dos voces de Piper en español. También se pueden añadir desde Hugging Face o buscar en el PC.
- En Windows, el motor de audio, de 21 MB, se descarga de PyPI la primera vez y se comprueba su huella. En la librería: `pip install kiboengine[voz]`.
- El informe explica la parte de audio, y el diagrama de arquitectura muestra los cuatro motores y Qwen 3.6 en el núcleo propio.
- `python -m kiboengine hablar MODELO "texto"`, `kiboengine.sonido.Speaker` y `/v1/audio/speech` en el servidor.

## 0.35.1

- **Corregido: de un audio largo podía quedar escrito solo el principio.** Lo que sonaba bajo se tomaba por silencio y se saltaba. En una prueba de 5 minutos con la voz alejándose a los 20 segundos, se escribían 27 segundos; ahora, los 300.
- La voz baja se amplifica antes de escucharla, y el modelo decide si hay alguien hablando o solo ruido.
- Si un trozo con sonido da muy poco texto, se escucha otra vez entero.
- Al terminar se indica cuánto tiempo no tenía voz reconocible.

## 0.35.0

- **Qwen 3.6 35B lee los textos largos un 32 % más rápido.** En un portátil con RTX 3050 Ti de 4 GB y 16 GB de RAM, leer 2.400 tokens en modo ultra pasó de 20,6 a 15,6 segundos: media de cuatro lecturas de cada forma, alternadas en la misma sesión. Sin los núcleos tensoriales, 17,7.
- El procesador y la tarjeta se reparten la lectura para acabar a la vez, y el reparto se corrige en cada capa. Antes la tarjeta hacía casi todo y el procesador esperaba. Quién calcula cada parte no cambia el resultado.
- En tarjetas RTX 30 o más nuevas se usan sus núcleos tensoriales, con enteros de 16 bits. Al abrir el modelo se comprueba que dan los mismos bits que el procesador; si no, no se usan.
- Con los núcleos tensoriales, las puntuaciones de las palabras cambian muy poco respecto a la 0.34. En la prueba, las 80 palabras escritas fueron las mismas, pero en otro texto alguna podría variar. Para leer como antes: `KIBO_TENSOR=0`.
- También lo usan los demás Qwen con expertos en GGUF, sin medir. Gemma 4 y gpt-oss leen igual que antes.
- **Corregido: un GGUF añadido desde otra carpeta del PC iba por llama.cpp aunque tuviera núcleo propio.** Con Qwen 3.6 35B escribía a unos 2,2 tokens/s. Basta con actualizar: no hay que añadir el modelo otra vez.
- **La primera vez que se abre, la aplicación mide el equipo**, elige los ajustes y recomienda modelos. Se repite si cambian la RAM, la tarjeta o el disco, y se puede saltar.
- Las velocidades que muestra la aplicación se corrigen con las respuestas de verdad en ese equipo.
- No usa más núcleos de los que de verdad aceleran el cálculo.
- Qwen 3.6 35B está en la lista de modelos para descargar.

## 0.34.0

- **Escribir es más rápido con Qwen 3.6 35B y Gemma 4 26B.** Decidir qué expertos leer en cada capa lo hace ahora una biblioteca en Rust, y cada palabra es una sola llamada. Las respuestas no cambian.
- Medido en dos pasos en un portátil con RTX 3050 Ti de 4 GB y 16 GB de RAM, con cinco respuestas de cada forma: Qwen 3.6 ganó un 8,5 % y después un 21 %; Gemma 4, un 13 % y después un 6 %. En la última prueba, las medianas fueron 13,0 y 15,9 tokens/s.
- También lo usan los demás Qwen con expertos en GGUF, sin medir. Si la tarjeta falla a mitad de una palabra, se sigue en el procesador.
- **Corregido: las descargas en pausa de modelos empezaban de cero** al instalar la librería con pip y `kiboengine[app]`, por un cambio en `huggingface_hub` 1.17. El instalador de Windows no tenía este fallo.
- GitHub prueba el motor en Windows, Linux y ARM con cada cambio.
- En un procesador ARM, KiboMicro explica por qué no puede ejecutarse.

## 0.33.0

- **Qwen 3.6 35B funciona entero con el núcleo propio, sin llama.cpp**: texto e imágenes. También los demás Qwen 3.5 y 3.6 con expertos, en GGUF. Si algo falla, llama.cpp sigue de respaldo.
- En un portátil con RTX 3050 Ti de 4 GB y 16 GB de RAM escribe unos 7,3 tokens/s, y la primera palabra de una pregunta corta tarda 3,8 segundos. En la misma sesión llama.cpp dio 4,1 y 7,3; en su mejor día, 6 y 6,2. Leer textos largos quedó parecido: 25 segundos para 2.800 tokens, frente a entre 21 y 28.
- Con el modelo ya abierto, responder una línea sobre un dibujo, un gráfico y un recibo tardó 20, 19 y 30 segundos. Con llama.cpp, 107, 131 y 204. Son medidas de una ejecución de cada uno.
- **Varias fotos o preguntas a la vez**: `engine.batch(...)`. Se leen juntas y cada experto se trae del disco una sola vez. Con 20 fotos pequeñas, Qwen 3.6 pasó de 11,5 a 6,8 segundos por foto y Gemma 4 de 7,9 a 6,4, con las mismas respuestas. Vale para los modelos de expertos; los densos responden de una en una.
- El motor hace sitio en la RAM antes de leer varias fotos y elige cuántas caben.
- Un GGUF suelto se abre con los datos que lleva dentro, sin archivos aparte.
- La atención de Qwen 3.6 y su experto fijo van en la tarjeta con los mismos bits que en el procesador. Si la tarjeta falla a mitad de una respuesta, se continúa en el procesador.
- Límite conocido: sin tarjeta NVIDIA, mirar una imagen con Qwen 3.6 es más lento que con llama.cpp, 59 segundos frente a 22 en una prueba con 4 hilos.

## 0.32.0

- **Gemma 4 mira y lee las imágenes con el núcleo propio, sin llama.cpp.** Los 1,1 GB de la parte que ve se leen del SSD capa a capa, y en la tarjeta ocupan entre 78 y 128 MB mientras mira. Los demás modelos que ven siguen usando llama.cpp.
- En un portátil con RTX 3050 Ti de 4 GB y 16 GB de RAM, leer una foto pequeña y responder una línea tarda 6,7 segundos, y no 21. Mediana de 48 fotos en modo ultra, con el modelo ya abierto; los 17 textos claros de la prueba salieron bien con los dos métodos.
- Mirar una foto pequeña tarda 0,9 segundos, y una de 900 × 600, 2,9. Sin tarjeta, 5,7 y 21,7 segundos en el mismo equipo.
- **Las instrucciones que se repiten no se vuelven a leer** al empezar otra conversación que empieza igual, con imágenes o sin ellas. El resultado es el mismo, bit a bit.

## 0.31.1

- **Imágenes en Texto, en Agentes y en la librería**, con los modelos que tienen su archivo `mmproj`, como Gemma 4 26B. Se adjuntan, se pegan o se arrastran, y el agente puede mirar las de su carpeta con `ver_imagen`. En la librería: `engine.chat("¿Qué ves?", images=["foto.jpg"])`, y lo mismo en `run`.
- Con Gemma 4 26B en un portátil con RTX 3050 Ti de 4 GB y 16 GB de RAM, acertó dos dibujos y un recibo de prueba. Abrir el modelo y responder a la primera imagen tarda cerca de un minuto; las siguientes empiezan entre 12 y 25 segundos.
- La parte que ve va en la tarjeta: mira cada imagen en 1 segundo, y no en 16. Si a la tarjeta le falta memoria, se repite en el procesador.
- **Corregido: los modelos con capas de memoria corta, como Gemma, recibían mucha menos conversación de la que cabe** al ejecutarlos con llama.cpp.
- La etiqueta del modo general ya no dice «CPU» cuando también usa la tarjeta.
- Quien ya tenía Gemma puede añadir solo la parte que ve, 1,2 GB, desde Biblioteca. Al pegar el enlace de un GGUF de Hugging Face también se descarga esa parte si existe.
- **Corregido: los modelos densos que casi caben en la RAM iban hasta 11 veces más lentos que con llama.cpp de fábrica**, por el tope de memoria. Ahora el tope no se aplica si faltan menos de 5 GiB.
- Experimento: `kiboengine.pareja` ejecuta un modelo denso original desde el disco y revisa en cada pasada varias palabras propuestas por su versión comprimida.
- **Nuevo apartado Ajustes**, con todo en un sitio: tema, modo, razonamiento, permisos de los agentes, micrófono, voz, carpetas, motor y datos guardados. Lo que estaba en Este PC y en Biblioteca se ha movido aquí.
- **Prueba del micrófono**: muestra si te oye, deja elegir cuál usar y, si falla, dice por qué y cómo arreglarlo.
- Dictar ya no se rinde al primer fallo: si el micrófono no admite los ajustes pedidos, prueba con el de Windows y sin ajustes.

## 0.31.0

- **Voz a texto con Whisper en el núcleo propio**, sin PyTorch: `python -m kiboengine voz MODELO audio.wav`. Mira solo el audio que hay, seguido del resultado de escuchar silencio, en vez de 30 segundos fijos; corta los audios largos en los silencios y escribe varios trozos a la vez.
- Sección Audio: dictar con el micrófono o soltar un audio o un vídeo, con tiempos, copia, texto y subtítulos. También hay un botón para dictar en Texto y en Agentes.
- La Biblioteca ofrece Whisper básico, pequeño y grande v3 turbo. El pequeño es el recomendado en español: en las pruebas solo falló una tilde.
- Con whisper-base en un Ryzen 7 5800U (máquina virtual, 4 hilos), entre 2,4 y 4,1 veces más rápido que faster-whisper en 8 bits.
- La función GELU ya no deja números casi cero, que hacían el producto siguiente hasta 30 veces más lento.
- Biblioteca más clara, en tres pestañas: Mis modelos, Añadir modelos y Carpetas. Cada modelo tiene un botón «Usar» que lo abre ya elegido, y borrar pasa a un menú.
- La Biblioteca busca los modelos de texto que ya tengas en este PC, también los de LM Studio, Ollama, Jan, GPT4All y la caché de Hugging Face. Se añaden sin copiarlos, y nombra los que vio y todavía no puede usar.
- Corregido: un modelo de voz o de imagen con formato de Hugging Face se tomaba por un modelo de texto.
- La carpeta de las descargas se puede cambiar después de instalar. Los modelos de la carpeta anterior no se mueven y se siguen viendo.
- El informe añade los modelos que ejecuta llama.cpp y la voz, y el diagrama de arquitectura muestra los tres motores.
- Si llama.cpp se compiló para otro procesador, el error lo dice.
- llama.cpp se abre siempre en su modo sin conexión.

## 0.30.0

- **Modo general: modelos de texto en GGUF de casi cualquier familia y compresión.** Si KiboEngine no tiene ficha para un archivo, lo ejecuta llama.cpp y KiboEngine decide el reparto entre tarjeta, RAM y disco. Usa tarjetas NVIDIA, AMD e Intel. Las AMD e Intel no se han probado.
- Probado con GLM-4.7-Flash, Qwen 3.6 35B y Qwen3-Next 80B, que ocupa el triple que la RAM del equipo. Con textos largos termina entre 8 y 10 veces antes que llama.cpp con sus valores de fábrica.
- Un modelo que no cabe en la RAM ya no la llena: en modo normal ocupa como mucho la mitad.
- En la Biblioteca se puede pegar el enlace de un GGUF de Hugging Face, que elige la compresión para ese PC, o la ruta de un archivo que ya tengas, sin copiarlo.
- El instalador incluye llama.cpp. En la librería, `python -m kiboengine general --instalar` lo descarga de su página oficial en Windows.
- Modelos de expertos en GGUF con los formatos Q4_K, Q5_K y Q6_K, empezando por Qwen3 30B y Qwen3 Coder 30B. Cada palabra lee la cuarta parte que con los pesos originales.
- En el equipo de pruebas, Qwen3 30B (18,6 GB) escribió entre 4,7 y 5,1 tokens por segundo en modo normal y 5,7 o 5,8 en ultra, con entre 2,2 y 4,1 GiB de RAM.
- La tarjeta guarda los expertos GGUF más usados y también lee los textos: 2.761 tokens en 45 segundos en vez de 137. Da los mismos bits que el procesador.
- Lector de documentos con Unlimited-OCR, de Baidu: fotos, capturas y PDF escaneados, con sus tablas. Sin PyTorch, en el procesador o en la tarjeta.
- Los agentes tienen `leer_imagen` cuando ese modelo está instalado. En la librería, `kit.lector(carpeta, modelo)`.
- En la Biblioteca hay un apartado de lectura y las dos versiones de 4 bits.

## 0.29.2

- Si el agente pide un archivo que no existe, recibe los nombres que sí hay en esa carpeta.
- El número de archivos abiertos ya no cuenta carpetas ni nombres equivocados.

## 0.29.1

- Corregido: en una carpeta con cientos de archivos, el agente no veía las subcarpetas. Ahora las ve primero, con cuántos archivos tienen y de qué tipo.
- El agente puede mirar el principio de varios archivos a la vez, y se le pide abrirlos antes de explicar una carpeta.
- Al terminar se indica cuántos archivos abrió.

## 0.29.0

- Agentes en la aplicación: eliges una carpeta y una tarea, ves cada paso y das permiso antes de cada cambio.
- Tres niveles: solo leer, cambiar archivos o ejecutar también programas. Buscar en internet va aparte y empieza apagado.
- Las tareas se guardan y se pueden continuar. Si cierras la ventana, la tarea se detiene.
- El instalador incluye lo necesario para leer PDF y Excel.

## 0.28.0

- Agentes: `engine.run(tarea, tools=[funciones])` deja que el modelo use funciones de Python, con límite de pasos y permisos.
- `tools` en `engine.chat` y en el servidor, con el formato de la API de OpenAI. Funciona con gpt-oss, Gemma 4 y Qwen.
- Al recibir el resultado de una herramienta, el modelo lee solo ese resultado y no toda la conversación.
- `kiboengine.kit`: herramientas ya hechas para archivos, tablas, terminal, internet, cálculo, plan y notas. Las que cambian algo piden permiso.
- MCP: usa herramientas de otros programas, con la versión de julio de 2026 del protocolo y las anteriores.
- `kiboengine agente MODELO --carpeta CARPETA`: un agente completo en la terminal.
- Si una tarea larga llena la memoria, se recortan los resultados antiguos y sigue.
- Gemma 4 escribe más rápido: de 3,7 a 5,5 tokens por segundo dentro de un agente y de 5,7 a 7,8 con una pregunta corta, en el equipo de pruebas.
- Corregido: la tarjeta perdía sitio para expertos durante la conversación, y la RAM podía echar uno que hacía falta en la misma capa.
- La memoria de la conversación en la tarjeta empieza corta y crece, y la parte fija de Gemma ya no se guarda dos veces.
- Leer un texto ya no borra lo aprendido sobre qué expertos usa el modelo al escribir.

## 0.27.0

- El motor se puede usar como librería: `from kiboengine import Engine`. Ver [docs/LIBRERIA.md](docs/LIBRERIA.md).
- `pip install` instala solo el motor. La aplicación es el extra `app`.
- `temperature`, `top_p` y `seed` en la librería y en el servidor. Antes el servidor los ignoraba.
- El servidor avisa con `finish_reason: "length"` cuando la respuesta llega al límite de tokens.
- Corregido: con `tokenizers` 1.0 no se podía conversar en una instalación nueva con pip.

## 0.26.4, 27 de diciembre de 2026

Primera versión del repositorio público.

- Licencia Apache 2.0.
- Conversación con gpt-oss, Gemma 4 26B, OLMoE, Qwen3-MoE y Loyal 6GB leyendo los pesos desde el SSD.
- Textos largos leídos por bloques en la tarjeta y guardados en el SSD.
- Conversaciones largas resumidas en un grafo, sin borrar el original.
- Imágenes con Qwen-Image 2512, vídeo con Wan 2.2 y 3D con TripoSG y Hunyuan3D-2mv.
- Ajustes del motor explicados y medidos en cada equipo.
