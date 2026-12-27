# De una imagen a un modelo 3D

`kiboengine 3d` ejecuta TripoSG (1.440 millones de parámetros, licencia MIT) con sus pesos originales. El programa oficial pide 8 GB de VRAM; este reparte los bloques entre la GPU y la RAM.

```
python -m kiboengine 3d foto.png   una imagen propia
```

El modelo se descarga antes en la Biblioteca de la aplicación (8 GB). Hay dos imágenes de prueba en `ejemplos/3d`. La imagen debe tener fondo transparente, liso o con un degradado suave.

Resultado en `artifacts/3d-...`: `modelo.glb` (Blender, Godot, Unity), `vista.png`, `entrada.png` y `metricas.json`.

## Cómo ahorra

- El codificador de imagen, el transformador y el decodificador nunca están juntos en la GPU.
- Los bloques que caben quedan fijos en la VRAM. El resto se copia desde la RAM, sin leer del disco en cada paso.
- Si falta VRAM, reduce los bloques fijos y repite el paso con los mismos datos.
- La superficie se busca de 64 a 512 celdas por lado y solo se calculan puntos cercanos a ella.

## Comprobado el 22 de diciembre de 2026

- Con pesos aleatorios diminutos y FP32 en CPU, el transformador, el decodificador y el muestreo coinciden con el código oficial con un error relativo menor que 1e-6 (`scripts/compare_triposg.py`).
- Nueve pruebas en `tests/test_shape.py`: malla cerrada y orientada, volumen, GLB, bloques móviles, recorte del fondo y color.
- Dos ejecuciones completas (sin color) con el modelo diminuto producen el mismo GLB.

## Medido en la RTX 3050 Ti de 4 GB (22 de diciembre de 2026)

Pesos reales, 50 pasos, 512 celdas por lado, convivencia `equilibrado`. Forma sin color.

| | Dinosaurio | Casa |
|---|---:|---:|
| Tiempo total | 188 s | 222 s |
| De ello, difusión | 103 s | 106 s |
| Pausas para no saturar el PC | 20 s | 25 s |
| Pico de VRAM reservada por el motor | 1,56 GB | 1,56 GB |
| Pico de RAM del proceso | 7,9 GB | 7,7 GB |
| Puntos calculados de la rejilla completa | 4,2 % | 6,4 % |
| Triángulos | 1.589.876 | 2.605.792 |

Esa ejecución guardó las mallas con las caras hacia dentro y conservó la sombra de la foto como una lámina en el suelo. Ambos fallos se corrigieron después; falta repetirla.

## Color

`kiboengine/shape/color.py` no usa otro modelo ni VRAM. Busca la cámara de cada foto por su silueta, proyecta los colores, mira en la foto el punto simétrico de lo que no se ve y extiende por la superficie los colores que rodean lo que no se ve.

La forma sale siempre de la foto de frente. El color admite tres más: `--atras`, `--izquierda` y `--derecha` (los lados son los del objeto). Si la silueta de una coincide menos del 70 %, se descarta con un aviso.

Prueba con una malla real y un color inventado, sobre la superficie que se ve desde fuera (24 de diciembre de 2026). «Mal» es una diferencia media mayor de 40 sobre 255:

| Fotos | Error medio | Mal |
|---|---:|---:|
| Frente, versión anterior | 28,7 | 29 % |
| Frente | 29,0 | 30 % |
| Frente y detrás | 16,9 | 9 % |
| Frente, detrás y los dos lados | 13,2 | 3 % |

Las fotos de esa prueba son proyecciones de la propia malla, así que encajan casi del todo. Con fotos reales encajarán peor. El color inventado no es simétrico, así que con una sola foto la prueba no refleja la mejora de las caras, que sí lo son: antes, la mejilla oculta tomaba color de lo que tenía detrás.

- Lo que no se ve en ninguna foto es una suposición: sale liso, sin detalle.
- La luz y las sombras de la imagen quedan pintadas.
- El color va por vértice (`COLOR_0`), no en una textura. En Blender puede hacer falta añadir un nodo Color Attribute al material.
- `--no-color` genera solo la forma.

## Pendiente

- Separar el fondo con un modelo. Ahora falla con fondos oscuros o con objetos: conviene revisar `entrada.png`. El 24 de diciembre de 2026 se corrigió el recorte de los bustos, que perdían los hombros y la ropa clara.
- Generar la parte trasera con un modelo de textura.

## Diferencias con el programa oficial

- El ruido inicial se genera en CPU, así que la misma semilla da otra variante.
- Las posiciones se codifican en FP32 y la malla se extrae con surface nets, sin la librería `diso`.
- No usa el recorte de fondo RMBG-1.4, cuya licencia no permite uso comercial.

Las imágenes de `ejemplos/3d` proceden del repositorio de TripoSG (VAST-AI-Research, licencia MIT), redimensionadas.
