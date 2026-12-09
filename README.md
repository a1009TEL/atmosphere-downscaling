# PUCPandas · Atmospheric Downscaling

Aplicación web para generar y explorar pronósticos atmosféricos de la Cordillera Blanca. El modelo transforma entradas GFS de 27 km en campos de 3 km sobre la rejilla WRF, con cuatro variables: humedad relativa (RH), temperatura (T) y viento U/V.

![Pantalla principal de PUCPandas](docs/images/home.png)
![thumnail](img/render-test-thumnail.png)

La inferencia de producción usa exclusivamente:

- notebooks/PUCPandas_modelo.ipynb: definición del modelo.
- models/modelo_final.pt: pesos asociados.
- data/static/static.npz: relieve y coordenadas de las rejillas.
- data/historical/test.npz: entradas históricas disponibles para pronosticar.

## Estructura

~~~text
.
├── backend/       API FastAPI e inferencia
├── frontend/      Interfaz React + Vite
├── notebooks/     Notebook del modelo
├── models/        Pesos del modelo final
└── data/
    ├── historical/  Entradas GFS
    ├── static/      Relieve y coordenadas
    ├── cache/       Resultados generados
    └── uploads/     Archivos cargados temporalmente
~~~

## Requisitos

- Python 3.10 o superior.
- Node.js 20 o superior.
- npm.
- GPU NVIDIA compatible y PyTorch CUDA, si se desea acelerar la inferencia.

## Instalación local

Después de clonar el repositorio:

### 1. Backend

Windows PowerShell:

~~~powershell
cd backend
python -m venv .venv
source .venv\Scripts\activate
python -m pip install -r requirements.txt
~~~

macOS/Linux:

~~~bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
~~~

### 2. Frontend

En otra terminal:

~~~bash
cd frontend
npm install
~~~

Si el archivo no existe, crea frontend/.env con:

~~~env
VITE_API_URL=http://localhost:8000
~~~

## Ejecución

Terminal 1, desde backend/ con el entorno virtual activado:

~~~bash
uvicorn main:app --reload --port 8000
~~~

Terminal 2, desde frontend/:

~~~bash
npm run dev
~~~

Abre http://localhost:5173.

Comprobación del backend: http://localhost:8000/api/health.

## Uso

1. Inicia backend y frontend.
2. En la aplicación, selecciona una fecha y hora histórica.
3. Ejecuta el pronóstico diario o genera el CSV completo/submuestreado.
4. Consulta el pipeline, los mapas y las estadísticas descriptivas.
5. Descarga el resultado desde la sección de mapas o mediante los botones de exportación.

![Dashboard de pronósticos](docs/images/dashboard.png)

### Tiempo de la primera inferencia

La primera ejecución del botón de inferencia es la más lenta porque carga el notebook, los pesos y prepara la caché:

- Con GPU NVIDIA y CUDA: aproximadamente 1–2 minutos.
- Sin GPU: aproximadamente 5–10 minutos, según la capacidad del equipo.

Las ejecuciones posteriores pueden reutilizar los resultados almacenados en data/cache/ y normalmente responden mucho más rápido o en ocasiones al instante. Estos tiempos son aproximados y pueden variar según la memoria disponible, el procesador y la carga del sistema.

## API principal

- GET /api/health: estado del servicio y del modelo.
- GET /api/artifacts: archivos requeridos disponibles.
- GET /api/historical: datos históricos detectados.
- POST /api/predict/historical: pronóstico para una fecha y hora.
- POST /api/predict/historical/all: CSV con todas las horas.
- POST /api/predict/historical/submission: CSV con el muestreo de submission.
- POST /api/predict/upload: validación de un archivo cargado.

## Verificación del frontend

~~~bash
cd frontend
npm run build
~~~

No subas al repositorio datos meteorológicos, pesos privados ni archivos generados de caché si el proyecto se distribuye públicamente.
