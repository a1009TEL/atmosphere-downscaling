# Modelo final de PUCPandas: pesos y predicciones

El modelo final **mezcla dos modelos**: 0.6 × **modelo del equipo** + 0.4 × **PucpPandaPrime**.
Con estos pesos exactos sacó **0.50661** en el leaderboard público. El 0.50680 salió de la misma receta, pero con un
entrenamiento anterior de Prime cuyos pesos se perdieron.

Explicación paso a paso, con animaciones: https://claude.ai/artifact/YJ3v7V1mwTcSvVnFsKhVnn

## Qué hay en esta carpeta

| Archivo | Qué es |
|---|---|
| `equipo/pesos_mejor_modelo.pt` | Modelo del equipo: 5 recetas (`cnn`, `unet`, `unet_inicio`, `unet_dia`, `transformer`) × 3 semillas = 15 redes, en float16. Cada receta guarda además `media`, `desv`, `tabla` (sesgo por hora y píxel) y `escala`. |
| `equipo/ridge00_equipo.npz` | Retoque lineal de las 00 UTC del equipo: `A`, `coef`, `promedio`, `media`, `desv`, `PESO_LINEAL` (0.7). |
| `prime/models/EXP06_{config}_s{semilla}.pt` | Prime: 7 configuraciones (`N1`, `N3`, `V`, `L`, `b16`, `lr1`, `ema`) × 3 semillas = 21 redes U-Net, en float32. |
| `prime/producto_EXP06.npz` | Lo que Prime necesita además de las redes: coeficientes de los dos ridge (`RG_*` general y `R0_*` de las 00 UTC) y, por configuración, `{config}_tab` (sesgo por hora y píxel), `_SD`, `_ymu`, `_ysd`, `_mu_x`, `_sd_x`. |
| `prime/resultados_EXP06.json` | Configuración exacta de cada red de Prime (horas de entrada, canales extra, etc.). |
| `prime/mezcla_pesos.json` | Peso de cada red de Prime por hora y variable (clave `"HH_VAR"`; `EXP01_N1` = la configuración `N1`). |
| `predicciones/final_0.50661.csv` | Predicción final del test (2 jul – 4 ago 2024), la que generan estos pesos. |
| `predicciones/solo_equipo_0.50372.csv` | Solo el modelo del equipo. |
| `predicciones/solo_prime.csv` | Solo Prime. |
| `codigo/notebook_equipo.ipynb` | Código del modelo del equipo: arquitecturas, entradas y `predecir`. |
| `codigo/notebook_prime_exp06.ipynb` | Código de Prime: entrenamiento de las 21 redes y de los ridge. |

Formato de los CSV: `id = AAAAMMDDHH_fila_columna`, más las columnas `RH` (%), `T` (K), `U` y `V` (m/s). La fila 0 es el sur.
La latitud y longitud de cada píxel están en `static.npz` de la competencia (`wrf_lats`, `wrf_lons`).
Los CSV incluyen la corrección de sesgo reciente δ, que solo sirve para el periodo del test. El producto no la usa.

Para cargar los pesos: `torch.load(archivo, map_location='cpu', weights_only=True)`. Las redes del equipo están en
float16: conviértelas con `{k: v.float() for k, v in pesos.items()}` antes de `load_state_dict`.

## Cómo se arma la predicción (GFS 17×13 → mapa 3 km 70×35)

**1. Modelo del equipo** (`notebook_equipo.ipynb`: celdas 11, 13, 15, 17, 19 y 23)
- Cada receta: `borrador = tabla[hora] + GFS estirado a 3 km`. La `cnn` no suma el GFS, solo la tabla.
- La predicción de una receta es `borrador + red(entrada) × escala`, promediada en sus 3 semillas.
- Se promedian las 5 recetas.
- A las 00 UTC: `0.7 × lineal + 0.3 × redes`, con `lineal = GFS estirado + tres_horas(GFS) @ A.T @ coef + promedio`.

**2. Prime** (`notebook_prime_exp06.ipynb`, secciones 3, 4 y 7)
- Cada configuración: `P = GFS estirado + tab[hora] + red(entrada) × SD`, promediada en sus 3 semillas.
- La entrada se normaliza con `mu_x` y `sd_x`.
- `N3` recibe además dos mapas, ambos normalizados con `ymu` y `ysd`: el ridge `RG` de esa hora y el ridge `R0` de las 00 UTC del mismo día.
- La mezcla usa los pesos de `mezcla_pesos.json`, que incluyen `RG` (o `R0` a las 00 UTC).
- Las horas que no son múltiplo de 3 usan el promedio de las redes `elegibles` para esa variable.
- Después, cada hora se alisa así: `0.6 × P(t) + 0.2 × P(t−1 h) + 0.2 × P(t+1 h)`, dentro del mismo día. Las 00 UTC no se tocan.

**3. Final:** `0.6 × equipo + 0.4 × Prime`. Al final, la humedad RH se recorta a 0–100.
