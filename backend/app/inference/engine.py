"""Single-model PUCPandas inference runtime."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


class InferenceError(RuntimeError):
    pass


class PucpandasEngine:
    def __init__(self, root: Path):
        self.root = root
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.static = np.load(root / "data/static/static.npz")
        self._final_model = None

    def _load_model(self):
        if self._final_model is not None:
            return self._final_model
        notebook = self.root / "notebooks/PUCPandas_modelo.ipynb"
        model_path = self.root / "models/modelo_final.pt"
        if not notebook.is_file():
            raise InferenceError("No se encuentra notebooks/PUCPandas_modelo.ipynb")
        if not model_path.is_file():
            raise InferenceError("No se encuentra models/modelo_final.pt")
        nb = json.loads(notebook.read_text(encoding="utf-8"))
        source = next(("".join(c.get("source", [])) for c in nb["cells"]
                       if c.get("cell_type") == "code" and "class ModeloFinal" in "".join(c.get("source", []))), None)
        if source is None:
            raise InferenceError("El notebook no contiene la clase ModeloFinal")
        ns = {"__file__": str(notebook), "__name__": "pucpandas_notebook_runtime"}
        exec(source, ns)
        self._final_model = ns["ModeloFinal"](str(model_path), dispositivo=str(self.device))
        return self._final_model

    def _validate(self, x: np.ndarray, times: np.ndarray):
        if x.ndim != 4 or x.shape[1:] != (17, 13, 4):
            raise InferenceError(f"Entrada inválida: se esperaba (N,17,13,4), llegó {x.shape}")
        if len(times) != len(x):
            raise InferenceError("La cantidad de tiempos no coincide con la entrada")

    @staticmethod
    def _stats(a):
        a = np.asarray(a, dtype=float)
        return {"min": float(a.min()), "max": float(a.max()), "mean": float(a.mean()), "std": float(a.std())}

    def _predict(self, x, times, sesgo):
        x = np.asarray(x, np.float32)
        times = np.asarray(times).astype(str)
        self._validate(x, times)
        pred, parts = self._load_model().predecir(x, times, partes=True, sesgo=sesgo)
        stages = {"gfs_interpolated": np.asarray(parts.get("gfs_interpolated", parts.get("gfs", np.zeros((len(x), 70, 35, 4), np.float32)))),
                  "final": np.asarray(pred)}
        final = np.asarray(pred)
        return {"variables": {k: final[..., i].tolist() for i, k in enumerate(("RH", "T", "U", "V"))},
                "stages": {k: v.tolist() for k, v in stages.items()},
                "shape": list(final.shape),
                "statistics": {k: self._stats(final[..., i]) for i, k in enumerate(("RH", "T", "U", "V"))},
                "metadata": {"device": str(self.device), "model": "PUCPandas_modelo.ipynb / modelo_final.pt", "single_model": True, "temporal_context": "notebook", "sesgo": bool(sesgo)}}

    def predict(self, x: np.ndarray, times: np.ndarray) -> dict[str, Any]:
        return self._predict(x, times, sesgo=False)

    def predict_historical(self, test_x, test_times, train_x=None, train_times=None, theoretical=False):
        return self._predict(test_x, test_times, sesgo=True)

