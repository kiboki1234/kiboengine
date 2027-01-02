# Colaborar con KiboEngine

Gracias por el interés. No hace falta permiso para hacer un fork.

## Preparar el proyecto

```
git clone https://github.com/TU_USUARIO/kiboengine
cd kiboengine
python -m venv .venv
.venv\Scripts\activate          en Linux: source .venv/bin/activate
pip install -e ".[app,crear,pruebas]"
python -m kiboengine
```

La aplicación es para Windows y tiene una versión experimental para Linux, que es donde más ayuda hace falta: [tareas abiertas](docs/LINUX.md#cómo-ayudar). El motor y las pruebas funcionan en los dos.

## Dónde está cada cosa

| Carpeta | Contenido |
|---|---|
| `kiboengine/swarm.py` | Motor de los modelos de expertos |
| `kiboengine/swarm.cpp`, `swarm_gpu.c` | Núcleo nativo, para el procesador y para la tarjeta |
| `kiboengine/families.py` | Lo propio de cada familia de modelos |
| `kiboengine/core` | Lectura del disco, cachés y segundo disco |
| `kiboengine/hilo.py`, `memo.py` | Memoria de conversaciones y lecturas guardadas |
| `kiboengine/image`, `video`, `shape` | Imágenes, vídeo y 3D |
| `kiboengine/app` | Ventana, servidor local y API |
| `micro` | KiboMicro, en C |
| `scripts` | Compilar, medir y crear el instalador |
| `artifacts` | Medidas originales de los gráficos |
| `web` | Página del proyecto. Se publica desde la rama `gh-pages`. `scripts/build_web.py` actualiza el informe |

## Probar

```
python -m pytest
```

Las pruebas usan modelos diminutos con pesos al azar y no descargan nada. Unas pocas se saltan si no está `models/SmolLM2-135M-Instruct`. Las de la tarjeta usan una simulada, que necesita `gcc`.

## Cambiar el núcleo nativo

El repositorio trae las bibliotecas compiladas. Si cambias `swarm.cpp` o `swarm_gpu.c`, hay que volver a crearlas:

```
pip install ziglang
python scripts/build_swarm.py --simde CARPETA_CON_SIMDE
python scripts/build_swarm_gpu.py                          necesita clang
```

## Proponer un cambio

1. Crea una rama y haz un cambio por propuesta.
2. Pasa las pruebas y añade una si corriges un error.
3. Abre un pull request y cuenta qué cambia y cómo lo comprobaste.

Dos reglas del motor:

- **La misma respuesta.** Un cambio que acelera los modelos de expertos debe dar los mismos tokens que antes.
- **Medir antes de afirmar.** Si dices que algo va más rápido, incluye el equipo, el comando y las dos medidas, hechas en la misma sesión. Con `scripts/measure_reading.py --before OTRA_VERSION` se comparan dos versiones.

## Medidas de otros equipos

En la aplicación, **Este PC**, **Medir mi PC**. El informe no incluye tu nombre, tus carpetas ni tus conversaciones. Compártelo en un issue.

## Licencia

Al proponer un cambio aceptas que se publique con la licencia Apache 2.0 del proyecto.
