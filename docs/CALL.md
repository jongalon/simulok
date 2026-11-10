# Simulok — `Call` (Hito 01)

`Call` representa una vocalización seleccionada, que puede incluir múltiples notas y silencios internos. No realiza detección, normalización, remuestreo, importación Raven ni persistencia de catálogos.

## Ejemplo de uso

```python
from simulok.call import Call

call = Call(
    call_id="call_001",
    audio_path="recordings/bird.wav",
    species="Parus major",
    individual_id="bird_01",
    active_intervals=[(0.2, 0.7), (0.5, 0.9)],
)

sample_rate = call.sample_rate  # Obtained from the WAV header
duration = call.duration        # Seconds, from WAV metadata
call.validate_audio()          # Complete validation: loads the audio
samples, sample_rate = call.load_audio()
```

## Reglas de datos

- `call_id`: cadena no vacía; la unicidad dentro del catálogo corresponde a `CallCatalog`.
- `audio_path`: ruta `.wav` (`str` o `Path`). La existencia y decodificación se comprueban al leer o validar. Las rutas relativas se interpretan respecto al directorio de trabajo actual; `CallCatalog` administrará la portabilidad.
- `species`, `individual_id`, `source_recording_id`: cadenas no vacías o `None`.
- `active_intervals`: lista de tuplas `(inicio, fin)` en segundos o `None`; se permiten solapamientos y orden arbitrario. `None` significa que faltan anotaciones, mientras que `[]` significa que se proporcionó una lista vacía. Los intervalos se copian superficialmente.
- `provenance`, `metadata`: diccionarios o `None`; se hace copia superficial (los objetos mutables anidados siguen compartidos).

## Lectura y validación

- `sample_rate` y `duration` consultan la cabecera mediante `soundfile.info`; no cargan todas las muestras ni validan por completo el contenido.
- `load_audio()` lee y devuelve `(numpy.ndarray, sample_rate)`, preservando canales (mono: 1D, multicanal: 2D), y rechaza audio sin muestras, valores `NaN`/infinitos e intervalos que excedan la duración.
- `validate_audio()` realiza esas mismas verificaciones completas y devuelve `None` si la señal es válida. Lee el WAV completo en memoria; para grabaciones grandes debe tenerse en cuenta el consumo de RAM.
- Un WAV inexistente o ilegible puede generar `soundfile.SoundFileError`.
- No se realizan conversiones a mono, resampling ni normalización.

## Dependencias y pruebas

Declarar `numpy` y `soundfile` como dependencias normales de Simulok; `pytest` como dependencia opcional de desarrollo. Instalar el proyecto en modo editable y ejecutar:

```powershell
python -m pip install -e ".[dev]"
python -m pytest tests/test_call.py -v
python -m pytest -q
```

El código y pruebas adjuntos se evaluaron en un entorno Linux independiente con Python, NumPy, SoundFile y pytest; deben ejecutarse de nuevo en el entorno Conda `simulok` de Windows antes de publicar.
