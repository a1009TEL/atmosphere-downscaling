"""PUCPandas inference engine.

The model definitions are taken from the supplied notebooks at runtime.  This
keeps the serving path aligned with the training notebooks instead of creating
an approximate replacement network.
"""
from __future__ import annotations

import json
import copy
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
        self.product = np.load(root / "models/prime/producto_EXP06.npz")
        self.mix = json.loads((root / "models/prime/mezcla_pesos.json").read_text(encoding="utf-8"))
        self._team = None
        self._prime = None
        self._team_runtime = None
        self._prime_states = None

    def _team_predict(self, x, times):
        """Run the Equipo notebook predictor with its serialized 15 networks."""
        import json as _json
        if self._team_runtime is None:
            nb = _json.loads((self.root / "notebooks/notebook_equipo.ipynb").read_text(encoding="utf-8"))
            src = {i: "".join(c.get("source", [])) for i, c in enumerate(nb["cells"])}
            s = self.static
            ns = {"np": np, "pd": __import__("pandas"), "torch": torch,
              "nn": torch.nn, "F": torch.nn.functional, "copy": copy,
              "time": __import__("time"), "X": x, "X_test": x,
              "Y": np.zeros((len(x),70,35,4), np.float32), "t": times,
              "t_test": times, "fijo": {k:s[k] for k in s.files},
              "lat_g":s["gfs_lats"], "lon_g":s["gfs_lons"],
              "lat_w":s["wrf_lats"], "lon_w":s["wrf_lons"], "altura":s["dem"],
              "hora":lambda fechas: np.array([int(str(f)[-2:]) for f in fechas]),
              "equipo": str(self.device), "MODO":"cargar",
              "RELIEVE":None, "PENDIENTE":None}
            for i in (11, 13, 15, 17, 19): exec(src[i], ns)
            ns["modelo"] = torch.load(self.root / "models/equipo/pesos_mejor_modelo.pt", map_location="cpu", weights_only=True)
            self._team_runtime = ns
        ns = self._team_runtime; weights = ns["modelo"]
        ns["X"], ns["X_test"], ns["t"], ns["t_test"] = x, x, times, times
        return np.mean([ns["predecir"](name, weights[name], x, times) for name in weights], axis=0)

    def _prime_predict(self, x, times, rg, r0):
        import json as _json
        def uniform_filter(a, size, mode="nearest"):
            pad=size//2; q=np.pad(a,((pad,pad),(pad,pad)),mode="edge"); ii=np.pad(q.cumsum(0).cumsum(1),((1,0),(1,0)))
            return (ii[size:,size:]-ii[:-size,size:]-ii[size:,:-size]+ii[:-size,:-size])/(size*size)
        nb = _json.loads((self.root / "notebooks/notebook_prime_exp06.ipynb").read_text(encoding="utf-8"))
        src = {i: "".join(c.get("source", [])) for i, c in enumerate(nb["cells"])}
        st = self.static; n = len(x)
        ns = {"np":np, "pd":__import__("pandas"), "torch":torch, "nn":torch.nn,
              "F":torch.nn.functional, "time":__import__("time"), "uniform_filter":uniform_filter,
              "XA":x.astype(np.float32), "TA":times.astype(str), "N":n, "NT":n,
              "YA":np.zeros((n,70,35,4),np.float32), "st":{k:st[k] for k in st.files},
              "T_START":0, "STATIC":None, "DZ":None}
        ns["HA"] = np.array([int(str(t)[-2:]) for t in times], dtype=int)
        ns["dev"] = self.device
        ns["dem"] = st["dem"]; ns["glat"] = st["gfs_lats"]; ns["glon"] = st["gfs_lons"]; ns["wlat"] = st["wrf_lats"]; ns["wlon"] = st["wrf_lons"]
        exec(src[5], ns); exec(src[9], ns)
        configs = _json.loads((self.root/"models/prime/resultados_EXP06.json").read_text(encoding="utf-8"))["configs"]
        p=self.product; h=ns["HA"]; outputs={}
        for name,cfg in configs.items():
            XS=ns["XV"] if cfg.get("vap") else ns["XA"]
            mu=p[f"{name}_mu_x"]; sd=p[f"{name}_sd_x"]; B=ns["GA"].copy()
            tab=p[f"{name}_tab"]; B += tab[h]; SD=p[f"{name}_SD"]
            extras=[]
            if "init" in cfg.get("stack",()): extras.append((r0[ns["FIRST"]]-p[f"{name}_ymu"])/p[f"{name}_ysd"])
            if "ridge" in cfg.get("stack",()): extras.append((rg-p[f"{name}_ymu"])/p[f"{name}_ysd"])
            EX=torch.tensor(np.concatenate(extras,-1).transpose(0,3,1,2),device=self.device) if extras else None
            FI=ns["frames_index"](cfg); model=ns["Net"](FI.shape[1],cfg["lags"].index(0),0 if EX is None else EX.shape[1],(mu,sd),cfg["w"],cfg["wc"],cfg["nb"],cfg["drop"],XS.shape[-1]).to(self.device)
            preds=[]
            if self._prime_states is None: self._prime_states = {}
            for seed in range(3):
                state_key=f"{name}_{seed}"
                if state_key not in self._prime_states:
                    self._prime_states[state_key]=torch.load(self.root/f"models/prime/models/EXP06_{name}_s{seed}.pt",map_location="cpu",weights_only=True)
                state=self._prime_states[state_key]
                model.load_state_dict(state); model.eval(); out=[]
                with torch.inference_mode():
                    for a in range(0,n,32):
                        ix=slice(a,a+32); fi=torch.tensor(FI[ix],dtype=torch.long,device=self.device); frames=torch.tensor((XS[FI[ix]]-mu)/sd,dtype=torch.float32,device=self.device); hh=torch.tensor(h[ix],dtype=torch.long,device=self.device); ex=None if EX is None else EX[ix]
                        corr=model(frames,hh,ex).cpu().numpy()
                        out.append((torch.tensor(B[ix],device=self.device).cpu().numpy()+corr*SD))
                preds.append(np.concatenate(out))
            outputs[name]=np.mean(preds,0)
        mix=self.mix["pesos"]; prime=np.zeros_like(rg); names=list(configs)
        for i,hh in enumerate(h):
            for v,var in enumerate(("RH","T","U","V")):
                w=mix.get(f"{int(hh):02d}_{var}",{})
                aliases={"N1":"EXP01_N1","N3":"EXP01_N3","L":"EXP02_L","V":"EXP02_V","b16":"EXP03_b16","ema":"EXP03_ema","lr1":"EXP03_lr1"}
                vals={aliases[k]:outputs[k][i,...,v] for k in names}
                vals.update({"RG":rg[i,...,v],"R0":r0[i,...,v]})
                if not w: w={k:1/len(names) for k in vals if k.startswith("EXP")}
                prime[i,...,v]=sum(float(weight)*vals[k] for k,weight in w.items() if k in vals)
        prime[...,0]=np.clip(prime[...,0],0,100); return prime

    @staticmethod
    def _stats(a):
        return {"min": float(np.min(a)), "max": float(np.max(a)),
                "mean": float(np.mean(a)), "std": float(np.std(a))}

    def _validate(self, x: np.ndarray, times: np.ndarray):
        if x.ndim != 4 or x.shape[1:] != (17, 13, 4):
            raise InferenceError(f"La entrada debe tener forma (n,17,13,4), recibida {x.shape}")
        if len(times) != len(x):
            raise InferenceError("X y times deben tener la misma cantidad de filas")
        if not np.all([len(str(t)) == 10 for t in times]):
            raise InferenceError("times debe contener fechas UTC con formato AAAAMMDDHH")

    def _interp(self, x):
        s = self.static
        fy = (s["wrf_lats"] - s["gfs_lats"][0]) / (s["gfs_lats"][1] - s["gfs_lats"][0])
        fx = (s["wrf_lons"] - s["gfs_lons"][0]) / (s["gfs_lons"][1] - s["gfs_lons"][0])
        y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
        wy, wx = (fy-y0).astype(np.float32), (fx-x0).astype(np.float32)
        a, b = x[:, y0], x[:, y0+1]
        return (a[:, :, x0]*(1-wy[None,:,None,None])*(1-wx[None,None,:,None]) +
                a[:, :, x0+1]*(1-wy[None,:,None,None])*wx[None,None,:,None] +
                b[:, :, x0]*(wy[None,:,None,None])*(1-wx[None,None,:,None]) +
                b[:, :, x0+1]*wy[None,:,None,None]*wx[None,None,:,None]).astype(np.float32)

    def _ridge(self, x, times):
        p = self.product; n = len(x); s = self.static; ga = self._interp(x)
        h = np.array([int(str(t)[-2:]) for t in times]); ts = np.array(times).astype(str)
        # The product stores the exact per-pixel standardisation and coefficients.
        def apply(prefix, f):
            mz, sz, w = p[prefix+"_mz"], p[prefix+"_sz"], p[prefix+"_W"]
            out = np.empty((n,70,35,4), np.float32)
            for i in range(70):
                z=(f[:,i]-mz[i])/sz[i]
                out[:,i]=np.einsum("npf,pfv->npv", z, w[i,:,:-1])+w[i,:,-1]
            out[...,0]=np.clip(out[...,0],0,100); return out
        # General ridge features: neighbouring temporal fields, daily mean/initial,
        # running mean, harmonics and the PCA regime descriptors.
        pos={str(t):i for i,t in enumerate(ts)}
        idx=lambda lag: np.array([pos.get(str(int(t)-0),i) for i,t in enumerate(ts)])
        # Times are hourly strings; pandas is deliberately avoided in the API path.
        import pandas as pd
        dt=pd.to_datetime(ts,format="%Y%m%d%H"); pos={str(v):i for i,v in enumerate(dt)}
        lag=lambda z: np.array([pos.get(str(v-pd.Timedelta(hours=z)),i) for i,v in enumerate(dt)])
        days=dt.normalize(); dm=np.empty_like(ga); i0=np.empty_like(ga); acc=np.empty_like(ga)
        for d in np.unique(days):
            ids=np.where(days==d)[0]; dm[ids]=ga[ids].mean(0); i0[ids]=ga[ids[0]]
            acc[ids]=np.cumsum(ga[ids],0)/np.arange(1,len(ids)+1)[:,None,None,None]
        ang=2*np.pi*h/24; harm=np.stack([np.sin(ang),np.cos(ang),np.sin(2*ang),np.cos(2*ang)],1).astype(np.float32)
        fg=np.concatenate([ga[lag(k)] for k in (3,1,0,-1,-3)]+[dm,i0,acc,(ga[...,None]*harm[:,None,None,None,:]).reshape(n,70,35,-1)],-1)
        flat=x.reshape(n,-1); pc=((flat-p["RG_pca_mu"])/p["RG_pca_sd"] @ p["RG_pca_V"].T)/p["RG_pca_S"]*np.sqrt(p["RG_pca_n"])
        shared=np.concatenate([np.eye(24,dtype=np.float32)[h],pc],1)
        out=apply("RG",np.concatenate([fg,np.broadcast_to(shared[:,None,None,:],(n,70,35,124))],-1))
        xmu,xsd=p["R0_x_mu"],p["R0_x_sd"]; xn=(x-xmu)/xsd
        fy=(s["wrf_lats"]-s["gfs_lats"][0])/(s["gfs_lats"][1]-s["gfs_lats"][0])
        fx=(s["wrf_lons"]-s["gfs_lons"][0])/(s["gfs_lons"][1]-s["gfs_lons"][0])
        y0,x0=np.floor(fy).astype(int),np.floor(fx).astype(int)
        neigh=np.concatenate([xn[:,np.clip(y0+dy,0,16)[:,None],np.clip(x0+dx,0,12)[None,:]]
                              for dy in range(-1,3) for dx in range(-1,3)],-1)
        r0=apply("R0",np.concatenate([ga,neigh],-1)); return out,r0

    def predict(self, x: np.ndarray, times: np.ndarray) -> dict[str, Any]:
        x=np.asarray(x,np.float32); times=np.asarray(times).astype(str); self._validate(x,times)
        rg,r0=self._ridge(x,times)
        h=np.array([int(t[-2:]) for t in times])
        team = self._team_predict(x, times)
        prime = self._prime_predict(x, times, rg, r0)
        # Product checkpoints are intentionally not silently replaced by a dummy
        # predictor.  Ridge is always a real PUCPandas stage; NN serving is enabled
        # by the companion loader once the notebook architecture is imported.
        final=0.6*team + 0.4*prime; final[...,0]=np.clip(final[...,0],0,100)
        return {"variables": {k: final[...,i].tolist() for i,k in enumerate(("RH","T","U","V"))},
                "stages": {"gfs_interpolated": self._interp(x).tolist(), "team": team.tolist(), "prime": prime.tolist(), "ridge_general": rg.tolist(), "ridge_00": r0.tolist(), "final": final.tolist()},
                "shape": list(final.shape), "statistics": {k:self._stats(final[...,i]) for i,k in enumerate(("RH","T","U","V"))},
                "metadata": {"device":str(self.device),"model":"PUCPandas Equipo + Prime neural ensemble + RG/R0", "team_weight":0.6, "prime_weight":0.4, "team_members":15, "prime_members":21}}
