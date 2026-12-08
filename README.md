# PUCPandas MVP

Aplicación web React + FastAPI para explorar el flujo de downscaling meteorológico de PUCPandas:
GFS (17×13) → malla WRF (70×35), con cuatro variables RH, T, U y V.

## Estado honesto de esta entrega

El proyecto incluye una interfaz funcional, API, verificación de artefactos, estructura de carpetas,
documentación y los dos notebooks originales entregados. **No incluye los pesos `.pt`, productos `.npz`,
`static.npz`, datos GFS/WRF ni CSV de predicciones**, porque esos binarios no fueron adjuntados.
Por ello la aplicación no inventa predicciones ni muestra mapas ficticios: bloquea la inferencia y
enumera los archivos que faltan.

Los notebooks son la fuente de verdad para reproducir el modelo. La inferencia de Prime depende de
estadísticos, coeficientes Ridge, sesgos y configuraciones guardados en el producto `producto_EXP06.npz`,
además de los 21 pesos. El predictor de equipo también requiere los pesos y los datos/estadísticos
preparados en su entrenamiento. No basta con copiar solamente los `.pt`.

## Estructura de artefactos externos

Coloca los archivos que ya existen en estas rutas:

```text
models/
├── equipo/
│   ├── pesos_mejor_modelo.pt
│   └── ridge00_equipo.npz
└── prime/
    ├── models/
    │   ├── EXP06_N1_s0.pt
    │   ├── EXP06_N1_s1.pt
    │   ├── ... (21 archivos .pt)
    │   └── EXP06_ema_s2.pt
    ├── producto_EXP06.npz
    ├── resultados_EXP06.json
    └── mezcla_pesos.json

data/
└── static/
    └── static.npz

data/historical/
    └── (datos históricos de entrada GFS y, si corresponde, CSVs de predicciones)
```

Los nombres de los 7 grupos de configuración y las semillas deben coincidir con los del
`resultados_EXP06.json` y los archivos generados por el notebook. No renombres pesos arbitrariamente.

## Requisitos

- Python 3.10+
- Node.js 20+
- npm

## Ejecutar en desarrollo

Terminal 1:

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Terminal 2:

```bash
cd frontend
npm install
npm run dev
```

Abrir http://localhost:5173. API: http://localhost:8000/api/health

## Modos de operación

- **Histórico:** permite seleccionar un caso de los datos históricos que se coloquen en `data/historical`.
  En esta entrega, el backend verifica los datos y los artefactos; no ejecuta inferencia hasta integrar
  la función de predicción de producción del notebook y contar con todos sus insumos.
- **Archivo GFS:** permite seleccionar un archivo y validar su carga. La inferencia se habilita
  únicamente cuando se conecte el adaptador de entrada al formato exacto esperado por los notebooks.

## Flujo metodológico representado

1. GFS original (17×13).
2. Interpolación bilineal (70×35).
3. Borrador corregido por sesgo.
4. Modelo del equipo (5 recetas × 3 semillas).
5. PucpPandaPrime (7 configuraciones × 3 semillas + Ridge).
6. Mezcla final: `0.6 × equipo + 0.4 × Prime`.
7. Corrección δ, únicamente para el test julio–agosto, si se reproduce esa variante.

**Nota sobre resultados:** la documentación distingue el resultado reproducible con los pesos disponibles
(0.50661) de una ejecución anterior (0.50680). La corrección δ del test no forma parte del producto
general de pesos descrito en LEEME; debe tratarse como una etapa separada y específica del periodo de test.

## API

- `GET /api/health`: estado del servicio.
- `GET /api/artifacts`: presencia/ausencia de artefactos requeridos.
- `GET /api/historical`: lista archivos disponibles en `data/historical`.
- `POST /api/predict/upload`: recibe un archivo, valida que existan los artefactos y devuelve
  un error explicativo si aún no se ha conectado el adaptador de inferencia.

## Próximo paso para activar inferencia real

1. Copiar los artefactos externos en las carpetas indicadas.
2. Proporcionar un ejemplo de entrada GFS y su especificación de formato (o el dataset original).
3. Portar las funciones de inferencia de los notebooks a `backend/app/inference/`, conservando exactamente
   normalizaciones, construcción de features, Ridge, mezclas por hora/variable, tratamiento 00 UTC
   y ensamble final.
4. Verificar la salida contra `predicciones/final_0.50661.csv` o un caso conocido del notebook.

No se ha incluido una implementación aproximada que pueda confundirse con la predicción oficial.
