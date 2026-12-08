from pathlib import Path
from typing import Optional
import shutil
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from .inference.engine import PucpandasEngine, InferenceError

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
DATA = ROOT / "data"
UPLOADS = DATA / "uploads"
HISTORICAL = DATA / "historical"
UPLOADS.mkdir(parents=True, exist_ok=True)
HISTORICAL.mkdir(parents=True, exist_ok=True)
ENGINE = None

app = FastAPI(title="PUCPandas MVP API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

REQUIRED = [
    ("models/equipo/pesos_mejor_modelo.pt", "Pesos del modelo del equipo"),
    ("models/equipo/ridge00_equipo.npz", "Ridge de las 00 UTC del equipo"),
    ("models/prime/producto_EXP06.npz", "Producto Prime: Ridge, sesgos y normalizaciones"),
    ("models/prime/resultados_EXP06.json", "Configuraciones Prime"),
    ("models/prime/mezcla_pesos.json", "Pesos de mezcla Prime"),
    ("data/static/static.npz", "Relieve y coordenadas estáticas"),
]
PRIME_MODELS = [f"models/prime/models/EXP06_{cfg}_s{seed}.pt"
                for cfg in ["N1", "N3", "V", "L", "b16", "lr1", "ema"]
                for seed in range(3)]

def artifact_status():
    rows = []
    for rel, label in REQUIRED:
        rows.append({"path": rel, "label": label, "exists": (ROOT / rel).is_file()})
    for rel in PRIME_MODELS:
        rows.append({"path": rel, "label": Path(rel).name, "exists": (ROOT / rel).is_file()})
    return rows

@app.get("/api/health")
def health():
    status = artifact_status()
    missing = [x["path"] for x in status if not x["exists"]]
    return {"service": "PUCPandas MVP API", "ok": True,
            "inference_ready": len(missing) == 0,
            "artifacts_found": len(status) - len(missing),
            "artifacts_total": len(status), "missing": missing}

@app.get("/api/artifacts")
def artifacts():
    status = artifact_status()
    return {"ready": all(x["exists"] for x in status), "artifacts": status}

@app.get("/api/historical")
def historical():
    files = []
    for p in sorted(HISTORICAL.iterdir()):
        if p.is_file() and p.suffix.lower() in {".npz", ".npy", ".csv", ".nc", ".grib", ".grb", ".grb2"}:
            files.append({"name": p.name, "size": p.stat().st_size})
    return {"files": files, "count": len(files)}

@app.post("/api/predict/run")
async def predict_run(file: UploadFile = File(...)):
    """Run the real product inference against an NPZ containing X and times."""
    if Path(file.filename or "").suffix.lower() != ".npz":
        raise HTTPException(415, "La inferencia requiere un NPZ con X y times.")
    raw = await file.read()
    import io
    try:
        z = np.load(io.BytesIO(raw), allow_pickle=False)
        if "X" not in z or "times" not in z:
            raise InferenceError("El NPZ debe contener las claves X y times")
        global ENGINE
        if ENGINE is None:
            ENGINE = PucpandasEngine(ROOT)
        result = ENGINE.predict(z["X"], z["times"])
        result.update({"accepted": True, "inference_started": False})
        return result
    except (InferenceError, KeyError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc

@app.post("/api/predict/historical")
async def predict_historical(date: str = Query("2024-07-02"), hour: str = Query("18")):
    """Run the bundled historical NPZ used by the demo mode."""
    candidate = HISTORICAL / "test.npz"
    if not candidate.is_file():
        raise HTTPException(404, "No existe data/historical/test.npz")
    try:
        global ENGINE
        if ENGINE is None: ENGINE = PucpandasEngine(ROOT)
        z = np.load(candidate, allow_pickle=False)
        wanted = date.replace("-", "") + str(hour).zfill(2)
        times = z["times"].astype(str)
        rows = np.where(times == wanted)[0]
        if len(rows) == 0:
            raise InferenceError(f"No existe la hora {date} {hour}:00 UTC en test.npz")
        result = ENGINE.predict(z["X"][rows], times[rows])
        result.update({"accepted": True, "inference_started": False, "message": "Inferencia histórica completada."})
        return result
    except Exception as exc:
        raise HTTPException(422, f"No se pudo ejecutar la inferencia histórica: {exc}") from exc

@app.post("/api/predict/upload")
async def predict_upload(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    allowed = {".npz", ".npy", ".nc", ".grib", ".grb", ".grb2"}
    if suffix not in allowed:
        raise HTTPException(415, "Formato no admitido. Usa NPZ, NPY, NetCDF o GRIB.")
    dest = UPLOADS / f"{uuid.uuid4().hex}_{Path(file.filename).name}"
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    status = artifact_status()
    missing = [x["path"] for x in status if not x["exists"]]
    if missing:
        return {
            "accepted": True,
            "inference_started": False,
            "message": "Archivo recibido, pero faltan artefactos del modelo. No se generó ninguna predicción.",
            "saved_as": str(dest.relative_to(ROOT)),
            "missing_artifacts": missing
        }
    if suffix != ".npz":
        return {"accepted": True, "inference_started": False,
                "message": "Para ejecutar inferencia, el archivo debe ser NPZ con X y times.",
                "saved_as": str(dest.relative_to(ROOT)), "missing_artifacts": []}
    try:
        z = np.load(dest, allow_pickle=False)
        global ENGINE
        if ENGINE is None: ENGINE = PucpandasEngine(ROOT)
        result = ENGINE.predict(z["X"], z["times"])
        result.update({"accepted": True, "inference_started": False,
                       "saved_as": str(dest.relative_to(ROOT)), "missing_artifacts": []})
        return result
    except Exception as exc:
        raise HTTPException(422, f"No se pudo ejecutar la inferencia: {exc}") from exc
