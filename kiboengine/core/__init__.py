"""Núcleo común de KiboEngine. No sabe qué modelo se ejecuta.

* ``native``: el motor nativo (lecturas, productos y atención) visto desde Python.
* ``store``: archivos SafeTensors leídos directamente del SSD.
* ``cache``: qué se queda en memoria y qué se adelanta.
* ``../swarm_gpu.py``: expertos en la memoria de vídeo.
"""
