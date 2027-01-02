# Aplicación de escritorio

Se instala con `KiboEngine-Instalador-VERSIÓN.exe`: 70 MB, sin permisos de administrador y sin tener Python. Deja accesos en el escritorio y en el menú Inicio. En la copia de desarrollo se abre con `KiboEngine.cmd`.

El instalador pregunta dónde guardar los modelos. Si se elige una carpeta que ya los tiene, los reconoce. Desinstalar nunca borra esa carpeta.

Al abrirse muestra una ventana de carga hasta que los modelos y las conversaciones están listos.

| Módulo | Submenú | Qué hace |
|---|---|---|
| Texto | Conversar, Modelos | Guarda las conversaciones y muestra el razonamiento aparte |
| Agentes | | El modelo trabaja en una carpeta: lee, cambia archivos, consulta tablas o ejecuta programas, con tu permiso |
| Imágenes | Crear, Tus imágenes, Modelos | Qwen-Image 2512, 20.000 millones de parámetros. Lee 41 GB del disco en cada uno de sus cuatro pasos |
| Vídeo | Crear, Tus vídeos, Modelos | Wan 2.2 A14B. Una o varias escenas que se unen en un solo vídeo |
| Audio | Voz a texto, Texto a voz, Modelos | Dictar, pasar a texto un audio o un vídeo, y leer un texto en voz alta |
| Modelos 3D | Crear, Tus modelos 3D, Modelos | A partir de fotos, con visor. Con TripoSG la forma sale de la foto de frente y las demás dan color. Con Hunyuan3D-2mv todas dan forma |
| Biblioteca | Todos y por tipo | Modelos comprobados, con buscador y orden según el PC, y cualquier modelo de texto compatible de Hugging Face. Las descargas continúan donde quedaron tras una pausa o un corte |
| Este PC | Equipo, Medir velocidad, Experimental | Ficha del equipo, controlador de NVIDIA, componente de imágenes, vídeo y 3D, **Medir mi PC** y KiboMicro |
| Investigación | | Informe con el método, la arquitectura, las medidas y las referencias. Se guarda como PDF |
| Ajustes | General, Voz y micrófono, Carpetas, Motor, Datos y espacio | Todos los ajustes del programa. Incluye una prueba del micrófono que dice qué falla y cómo arreglarlo |

Abajo a la izquierda, **Uso del PC** muestra cada segundo el procesador, la RAM, la tarjeta y los discos de todo el equipo. Se oculta con la flecha, y oculto no mide nada.

## Agentes

Elige una carpeta, di qué quieres y mira los pasos. Hace falta gpt-oss, Gemma 4 u otro modelo que sepa usar herramientas.

| Qué puede hacer | Herramientas | ¿Pide permiso? |
|---|---|---|
| Solo leer | Ver, leer y buscar en los archivos, consultar tablas, calcular | No |
| Leer y cambiar archivos | Además: escribir, editar, mover, borrar y guardar notas | Sí. Se puede permitir siempre en esa tarea |
| También ejecutar programas | Además: órdenes de Windows y programas de Python | Sí, cada vez |
| Buscar en internet, aparte | Wikipedia y abrir páginas | Abrir un sitio nuevo, sí |

- Las herramientas de archivos no salen de la carpeta. Lo que se cambia o se borra deja una copia en `.kiboengine/copias`.
- **Una orden o un programa sí puede tocar todo tu PC.** Léelo entero antes de permitirlo.
- Si **Unlimited-OCR** está instalado, el agente también lee fotos, capturas y PDF escaneados. Tarda cerca de un minuto por página y puede equivocarse: revisa las cifras importantes.
- **Imágenes.** Con un modelo que las vea, como Gemma 4 26B, puedes adjuntarlas, pegarlas o arrastrarlas al mensaje, y el agente puede mirar las de la carpeta. En Texto funciona igual. Si ya tenías Gemma, en Biblioteca pulsa «Añadir visión, 1,2 GB».
- Las tareas se guardan en `agentes/` y se pueden continuar. Si cierras la ventana, la tarea en curso se detiene, pero lo que ya hizo no se deshace.
- Mientras un agente trabaja no se puede conversar con el modelo.
- Los servidores MCP todavía se usan solo desde la terminal y la librería.

## Medir mi PC

Repite tres veces la misma pregunta con el modelo elegido y guarda un informe en `mediciones/`, con el equipo, la velocidad, la RAM y una huella de la respuesta. Con la misma versión y el mismo modelo, dos equipos deberían dar la misma huella: si no, conviene avisar. No incluye nombres, carpetas ni conversaciones, y no se envía a ninguna parte.

## Continuar un vídeo

En un vídeo terminado, **Continuar este vídeo** añade una escena sin repetir las anteriores. Hay dos formas:

| Opción | Qué hace | Modelo |
|---|---|---|
| Sigue la misma toma | Arranca en el último fotograma: mismo protagonista, mismo lugar | Wan 2.2 A14B desde imagen, 60 GB más |
| Corta a otra toma | Escena nueva. El protagonista puede cambiar: hay que describirlo igual | Wan 2.2 A14B |

El modelo solo ve el último fotograma, no el movimiento, así que la velocidad puede cambiar en la unión. En cadenas largas, los colores y los detalles se van desviando. Una toma de hasta 1 minuto se divide sola en tramos de 5 segundos encadenados así. **Quitar la última escena** permite repetirla. El mismo modelo anima una imagen propia.

Comprobado con pesos diminutos frente a la implementación oficial. Falta probarlo con los pesos reales.

## Cómo está hecha

* La ventana es Microsoft Edge en modo aplicación. El servidor usa solo la biblioteca estándar de Python y no carga PyTorch.
* Cada modelo corre en su propio proceso. Al cambiar de modelo o generar un vídeo, el anterior se cierra y devuelve toda su memoria. Tras 15 minutos sin uso también se cierra.
* Imágenes, vídeos y 3D van en una cola, de uno en uno. Un vídeo detenido continúa desde la última escena y el último paso guardado.
* Al cerrar la ventana, el programa termina en unos minutos. Si hay un vídeo o una descarga en marcha, espera a que acabe.
* Los archivos están en `creaciones/`, `conversaciones/`, `agentes/`, `mediciones/` y `models/`. Los errores, en `app.log`.

## Cualquier GGUF

En la Biblioteca, al final, pega el enlace de un modelo GGUF de Hugging Face o la ruta de un archivo que ya tengas. Un archivo tuyo no se copia: la aplicación recuerda dónde está.

Si KiboEngine tiene ficha para ese modelo y su formato, usa su propio motor. Si no, lo ejecuta [llama.cpp](https://github.com/ggml-org/llama.cpp), que conoce casi todas las familias, y KiboEngine decide el reparto:

- **La versión.** De las que ofrece la página elige Q4_K_M, una mejor si sobra memoria o una menor si no cabe. Puedes cambiarla.
- **La conversación.** La más larga que no pase de un sexto de la RAM.
- **La tarjeta.** Tantas capas como quepan. En los modelos de expertos, los expertos más usados. Sirven tarjetas NVIDIA, AMD e Intel, aunque las AMD e Intel no se han probado.
- **La RAM.** Si el modelo no cabe, evita la segunda copia que hace llama.cpp y deja que el sistema lea del disco lo que falte. En modo normal ocupa como mucho la mitad de la RAM del equipo, y en modo tranquilo, el 30 %.

Un modelo sin expertos que no cabe entre la RAM y la tarjeta funciona, pero muy lento: usa todos sus pesos en cada palabra. En este modo las conversaciones largas no se resumen y no se pueden adjuntar imágenes. Una familia muy nueva puede necesitar una versión posterior de llama.cpp.

## Qué modelos se pueden añadir

Antes de descargar se comprueba el `config.json` en Hugging Face. Entran gpt-oss, Qwen3-MoE y OLMoE, con el motor de expertos, y los modelos densos sin cuantizar que usen SafeTensors y no necesiten código propio. Las demás familias de expertos y las versiones comprimidas se usan en GGUF. Las excepciones están en la biblioteca: Gemma 4 26B, con el GGUF de 4 bits que publica Google; Qwen3 30B y Qwen3 Coder 30B, en GGUF Q4_K_M; y Loyal 6GB, un Qwen3.8 27B con pesos de tres valores. La velocidad que se muestra es una estimación a partir de tu RAM, tu GPU y tu disco.

## Cuánto usa del PC

Con los modelos de expertos se elige al lado del modelo. La respuesta es la misma en los tres modos, salvo en Loyal 6GB, donde alguna palabra puede cambiar porque la tarjeta y el procesador redondean distinto. Cambiar de modo vuelve a cargar el modelo.

| | Tranquilo | Normal | Ultra |
|---|---|---|---|
| Núcleos del procesador | La mitad | Todos con Gemma 4, Loyal 6GB o sin tarjeta NVIDIA, si no la mitad | Todos |
| RAM que intenta dejar libre | 3 GB | 1,5 GB | 0,75 GB |
| RAM para guardar expertos | Hasta 3 GB | Hasta 6 GB | La que sobre |
| Tarjeta NVIDIA | Puede dormirse entre cálculos | Despierta mientras escribe, si está enchufado | Igual que Normal |
| Prioridad frente a otros programas | Baja | Baja | Normal |

## Loyal 6GB

No tiene expertos: usa sus 6,2 GB en cada palabra. Las últimas capas van a la tarjeta, tantas como quepan, y las demás a la RAM. No lee el disco mientras escribe. El procesador consulta tablas de tres en tres pesos en lugar de multiplicarlos, y las sumas enteras son exactas. La entrada de cada matriz se redondea a 8 bits, igual que en llama.cpp. En la aplicación la conversación llega a unas 6.000 palabras (8.192 tokens). Es la primera versión del modelo y su autor sigue entrenándolo.

## La primera vez

Al abrir por primera vez, KiboEngine propone medir el PC. Tarda menos de un minuto y se puede saltar.

1. Mide el disco con entre 1 y 16 lecturas a la vez. Si aún no hay modelos, escribe un archivo de prueba de 1 GB y lo borra al terminar.
2. Mide el procesador con distintos números de núcleos.
3. Mide la tarjeta NVIDIA, si la hay: cuánto tarda en recibir datos y cuánto calcula.

Con eso elige los ajustes y recomienda hasta tres modelos para conversar que quepan en el disco. Las velocidades son estimaciones. Después apunta a qué velocidad responde cada modelo que uses y corrige con ello las demás. Nada sale del PC.

Vuelve a proponerlo si cambian la RAM, la tarjeta, los núcleos o el disco de los modelos. Si se midió con batería o con otros programas trabajando, lo avisa. Se puede repetir en Este PC, Equipo.

## Ajustes del motor

KiboEngine elige cuánto usar de cada equipo. En Ajustes, Motor, cada valor dice qué hace, qué pasa al subirlo o bajarlo y qué significa en ese PC. «Medir este equipo» prueba unos segundos el disco y el procesador para afinar la elección y las estimaciones. Sin la ventana, lo mismo con:

    python -m kiboengine.tuning --medir models/gpt-oss-20b --modelo models/gpt-oss-120b
    python -m kiboengine.tuning --poner lecturas=8 ram_libre=3
    python -m kiboengine.tuning --auto

| Ajuste | Qué controla | Automático |
|---|---|---|
| `ram_expertos` | RAM para las partes del modelo que más se repiten | 40 % de la RAM, y al menos 6 GB si caben |
| `ram_libre` | RAM que deja a lo demás | 1,5 GB |
| `hilos` | Núcleos que calculan | La mitad con tarjeta NVIDIA y todos sin ella. Gemma y Loyal, todos |
| `tarjeta` | Usar la tarjeta NVIDIA | Sí, si la hay |
| `video_libre` | Memoria de vídeo que no toca | 0,5 GB |
| `lecturas` | Lecturas a la vez del disco | Las que mejor miden, o 4 |
| `lote` | Tokens que lee juntos | Todos si la RAM alcanza |
| `contexto` | Tokens de cada chat que el modelo tiene delante | 32.768, o menos si falta RAM |
| `umbral` | Tokens desde los que usa la tarjeta al leer | Lo mide con cada modelo |

Son los valores del modo normal. Las respuestas no cambian con ninguno. Las estimaciones de velocidad son orientativas.

## Conversaciones largas

El modelo tiene delante hasta 32.768 tokens de cada chat, unas 20.000 palabras. Al llegar al 75 %, mientras lees la respuesta, resume lo antiguo y se queda con los últimos mensajes enteros. Si abres un chat que ya no cabe, lo resume antes de responder.

El resumen es un grafo pequeño: objetivo, decisiones, datos (de qué, qué relación, valor) y pendientes. Un dato nuevo sobre lo mismo sustituye al anterior. Los mensajes originales quedan enteros, con un índice de palabras. En cada pregunta, KiboEngine busca en ese índice y en los enlaces del grafo, y le da al modelo los trozos antiguos que tengan que ver.

Arriba del chat, «Lo que el modelo recuerda de la parte resumida» enseña el grafo y permite quitar lo que esté mal. Todo queda en `memoria/hilo.sqlite`, en este equipo, y se borra con la conversación. Cada chat tiene el suyo: no se comparte entre chats. El tamaño se cambia en Ajustes del motor, Memoria de cada chat.

## Textos largos

La tarjeta calcula la lectura de textos largos por bloques, y la comparación de cada token con los anteriores también va en ella. La primera vez que un modelo de expertos lee un texto, guarda lo calculado en `lecturas`, por tramos de 256 tokens. Si otro mensaje empieza igual, recupera esos tramos del disco en vez de calcularlos. El resultado es el mismo. Ocupa 8 GB como máximo, deja al menos 20 GB libres en el disco y se borra al borrar una conversación. Se puede vaciar o desactivar en Ajustes, Datos y espacio.

## Segundo disco

Los modelos de expertos que no caben en la RAM van más rápido si se leen de dos discos a la vez. Si el equipo tiene otro SSD interno, KiboEngine mide los dos y, si compensa, copia en él los expertos que más se leen. Lo hace solo, enchufado y sin conversación en marcha.

* Deja libres al menos 10 GB, o un 2,5 % del disco si es más. Si el disco baja de 5 GB, reduce la copia o la quita.
* La copia está en la carpeta `KiboEngine-copia` de ese disco. Se quita en **Ajustes**, Datos y espacio, al borrar el modelo o al desinstalar.
* Si el segundo disco falla, tarda más de 1,5 segundos en una lectura o frena, se sigue solo con el primero.

## Cómo se adapta a cada equipo

Con gpt-oss y otros modelos de expertos en BF16 o MXFP4, al cargar se mide la atención en el procesador y en la tarjeta de ese equipo, en menos de un segundo, y se deja donde sea claramente más rápida.

| Se comprueba | Para qué |
|---|---|
| RAM total y libre | Tamaño de la caché y de la conversación, y qué modelos no caben |
| Controlador de NVIDIA | Avisa si hay tarjeta y falta, o si es más antiguo que el que acompaña a su versión de CUDA |
| Tarjeta NVIDIA y su memoria libre | Cuántos expertos o bloques van en ella. Sin NVIDIA, el texto usa el procesador |
| Velocidad del disco, leyendo pesos reales | Velocidad que se anuncia para cada modelo |
| AVX2 | Sin él, el motor avisa y no arranca |
| Vídeos ya hechos | Corrigen el tiempo que se anuncia para los siguientes |

Con esos datos se marca el modelo de texto recomendado y se impide descargar lo que no puede funcionar, con el motivo.

En Linux hay una [versión experimental](LINUX.md).

Mínimos: Windows de 64 bits, AVX2 y 8 GB de RAM. Con 8 GB, el texto va justo salvo con modelos pequeños, el vídeo necesita además una NVIDIA de 4 GB y el 3D puede quedarse corto. **Solo se ha medido en un PC**, con 16 GB de RAM y una RTX 3050 Ti; los demás casos se han simulado. Las tarjetas AMD e Intel no se usan todavía.

## API

Compatible con la de OpenAI para conversar, en `http://127.0.0.1:11500/v1`, mientras la aplicación esté abierta. Sin ventana: `python -m kiboengine.app --servidor`.

```
curl http://127.0.0.1:11500/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"gpt-oss-20b\",\"messages\":[{\"role\":\"user\",\"content\":\"Hola\"}]}"
```

Sin `temperature` elige siempre la palabra más probable. Admite herramientas (`tools`) con gpt-oss, Gemma 4 y Qwen, pero no imágenes. Solo escucha en este equipo y rechaza peticiones de páginas web. No tiene contraseña: cualquier programa de este PC puede usarla.

## Qué lleva el instalador

* Python 3.12, el motor y todas las librerías, menos PyTorch. Con eso ya funcionan gpt-oss, OLMoE y Qwen3-MoE, también en la GPU.
* El vídeo, el 3D y los modelos densos necesitan PyTorch. La aplicación lo descarga de su página oficial en la versión de cada equipo: procesador (0,2 GB), NVIDIA (2,5 GB) o serie RTX 50 (3,3 GB).
* `AVISOS.txt` enumera los componentes y sus licencias.

Se construye desde Linux con `python scripts/build_installer.py --work CARPETA --micromamba ./micromamba`.

## Comprobado con Wine, sin Python instalado, el 23 de diciembre de 2026

Instalar, abrir, medir el disco, conversar con un modelo de expertos y con uno denso, instalar el componente de procesador, exportar y unir vídeo, negarse a actualizar con el programa abierto, actualizar conservando lo descargado y desinstalar conservando los modelos.

**Sin probar:** el instalador en un Windows real, las versiones de PyTorch para NVIDIA con Python 3.12 y la serie RTX 50.

## Pendiente

* Firma digital. Sin ella, Windows muestra un aviso de SmartScreen al abrir el instalador.
* Actualizaciones automáticas.
* Modelos de Hugging Face que piden aceptar una licencia.

Las figuras del informe salen de `investigacion.json`, que `python scripts/paper_data.py` genera a partir de `artifacts`. El texto está en `kiboengine/app/web/investigacion.html` y hay que revisarlo a mano si cambian las medidas.
