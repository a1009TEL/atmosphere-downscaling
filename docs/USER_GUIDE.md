# Guía rápida de uso · PUCPandas

## 1. Inicio

Al abrir la aplicación se muestra **Prediction studio**.

![Pantalla de inicio](images/home.png)

En esta pantalla puedes:

- Confirmar que el motor esté disponible mediante el indicador **Engine online**.
- Ver la resolución de entrada GFS: 27 km.
- Ver la resolución de salida WRF: 3 km.
- Confirmar las cuatro variables: RH, T, U y V.
- Revisar que los artefactos del modelo estén listos.

## 2. Ejecutar una predicción

En el panel **Forecast input**:

1. Mantén seleccionada la opción **Historical**.
2. Elige la fecha del pronóstico.
3. Selecciona la hora en UTC.
4. Pulsa **Run daily forecast**.

![Ejecución de una predicción](images/inference-running.png)

Durante el proceso aparecerá el estado de inferencia. Cuando termine, se mostrará el mensaje de finalización y los resultados quedarán disponibles en el Dashboard y en Weather maps.

![Predicción completada](images/inference-complete.png)

La primera ejecución puede tardar más porque carga el notebook y los pesos del modelo:

- Con GPU y CUDA: aproximadamente 1–2 minutos.
- Sin GPU: aproximadamente 5–10 minutos, según la capacidad del equipo.

## 3. Descargar predicciones

Desde el mismo panel de entrada tienes tres opciones:

- **Run daily forecast**: ejecuta la predicción para la fecha y hora seleccionadas.
- **Download all days**: genera y descarga las predicciones de todos los días disponibles.
- **Every 3 hours**: genera el archivo de submission seleccionando los registros cada tres horas.

![Opciones de descarga](images/inference-complete.png)

## 4. Dashboard

En el menú lateral, selecciona **Dashboard**.

![Dashboard de pronósticos](images/dashboard.png)

Esta vista muestra:

- Estado de la última predicción.
- Fecha y hora procesadas.
- Modelo utilizado.
- Tamaño de la rejilla de salida.
- Dispositivo de ejecución.
- Variables generadas.
- Tabla **Descriptive statistics** con media, mínimo, máximo y desviación estándar de RH, T, U y V.

Las estadísticas se actualizan después de ejecutar una nueva predicción.

## 5. Model pipeline

Selecciona **Model pipeline** para revisar el recorrido de la inferencia.

![Pipeline del modelo](images/pipeline.png)

Las etapas mostradas son:

1. **GFS input**: entrada meteorológica original.
2. **Interpolación**: transformación a la rejilla de alta resolución.
3. **Contexto temporal**: preparación de la información temporal usada por el notebook.
4. **ModeloFinal**: aplicación de los pesos del modelo.
5. **Resultado WRF**: campos finales de RH, T, U y V.

Puedes seleccionar una etapa para abrir su representación en Weather maps.

## 6. Weather maps

Selecciona **Weather maps** para visualizar el resultado espacial.

![Mapas meteorológicos](images/weather-maps.png)

En esta sección puedes:

- Cambiar entre RH, T, U y V.
- Ver el mapa de 70 × 35 celdas.
- Consultar el rango de valores del campo seleccionado.
- Revisar las estadísticas descriptivas.
- Descargar el CSV mediante **Download CSV**.

Si todavía no se ha ejecutado una predicción, la pantalla mostrará **Waiting for model output**. Primero ejecuta una inferencia desde Inicio.
