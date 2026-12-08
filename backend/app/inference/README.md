# Adaptador de inferencia

Este directorio queda reservado para el portado fiel de los notebooks.

No se debe cargar una red aislada y asumir que basta para predecir. En los notebooks se construyen
features temporales, normalizaciones, mapas estáticos, borradores, Ridge y mezclas que forman parte
del modelo. Prime además guarda auxiliares en `producto_EXP06.npz`.

Orden recomendado de implementación:

1. `preprocessing.py`: calendario, índices horarios, ventanas GFS, agregados diarios, interpolación,
   relieve, gradientes y flujo pendiente-arriba.
2. `team_predictor.py`: clases/redes y predicción de las cinco recetas con sus tres semillas;
   tabla de sesgo, escalas y Ridge de las 00 UTC.
3. `prime_predictor.py`: lectura del JSON de configuraciones, construcción exacta de `Net`,
   normalización, Ridge RG/R0, entradas extra, pesos por hora/variable y suavizado.
4. `ensemble.py`: combinación `0.6 * equipo + 0.4 * Prime`; δ solo si se solicita el modo test
   julio–agosto y se dispone de su serie de corrección.
5. `validation.py`: comparar con un caso conocido y comprobar dimensiones/unidades.

No se deben devolver mapas de ejemplo como si fueran resultados de inferencia.
