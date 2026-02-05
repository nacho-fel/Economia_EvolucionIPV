# Predicción del Precio de la Vivienda en España (SARIMAX + LSTM NARX)

Este proyecto desarrolla un **sistema de predicción del precio de la vivienda en España** a partir de series temporales y variables económicas/demográficas. Se comparan dos enfoques:

- **SARIMAX** (modelo clásico de series temporales con variables exógenas)
- **LSTM NARX** (red neuronal recurrente para capturar relaciones no lineales)

Además, el repositorio incluye scripts para análisis exploratorio y visualización (series temporales por CCAA, mapas coropléticos, correlaciones, etc.) y una memoria con contexto económico y lectura de resultados.

> El informe del proyecto describe el objetivo, las fuentes de datos (INE + scraping), la metodología y conclusiones económicas. :contentReference[oaicite:0]{index=0}

---

## System Overview

El sistema sigue este flujo general:

1. **Construcción del dataset**
   - Se carga un dataset unificado con precio de vivienda y variables explicativas (IPC, mano de obra, precios de materiales, hipotecas, inmigración, etc.).  
   - Para el caso nacional, se agregan medias por fecha.

2. **Modelado con dos enfoques**
   - **SARIMAX con exógenas**: selección automática de parámetros mediante `auto_arima` y ajuste con `SARIMAX`. Genera predicción histórica (test) e intervalos de confianza, y proyección futura bajo hipótesis sobre las exógenas. :contentReference[oaicite:1]{index=1}  
   - **LSTM NARX**: normalización, creación de secuencias y entrenamiento de una LSTM mejorada para predicción acoplada (histórica y futura). Se guardan métricas, predicciones y el modelo entrenado. :contentReference[oaicite:2]{index=2}

3. **Visualización y análisis**
   - Gráficas del índice de precios (IPV) nacional y por CCAA desde datos del INE. :contentReference[oaicite:3]{index=3}  
   - Análisis de relaciones entre variables (materiales vs precio, hipotecas vs precio, mano de obra vs precio) y **mapas coropléticos** por comunidad. :contentReference[oaicite:4]{index=4}

---

## Repository Structure

```bash
EvolucionIPV-EconomiaEmpresa/

├── models/
│   ├── model_SARIMAX.py              # Entrenamiento SARIMAX + predicción test y futura :contentReference[oaicite:5]{index=5}
│   └── model_LSTM.py                 # Entrenamiento LSTM NARX + predicción histórica y futura :contentReference[oaicite:6]{index=6}
│
├── visualization/
│   ├── visualization_INE.py          # Series IPV (España + CCAA) desde INE :contentReference[oaicite:7]{index=7}
│   └── visualization_Kaggle.py       # EDA + mapas coropléticos + relaciones variables :contentReference[oaicite:8]{index=8}
│
├── datasets/
│   ├── datos_unidos_meses.csv        # Dataset unificado (precio + exógenas) (ruta usada por modelos)
│   ├── IPV_base2015_INE.csv          # Dataset INE IPV (ruta usada por visualización INE)
│   ├── df_mineria_datos_edades.csv   # Edad media por comunidad (ruta usada por EDA)
│   └── df_mineria_datos_vivienda.csv # Geometrías para mapas (ruta usada por EDA)
│
├── models_forecast/                  # Resultados de predicción (imágenes + modelos + CSV)
│   ├── sarimax_model.pkl
│   ├── improved_lstm_model.pth
│   └── future_predictions.csv
│
├── images_INE/                       # Gráficas IPV por CCAA + España
├── images_analysis/                  # EDA (materiales, hipotecas, mano de obra, mapas)
│
└── Memoria_Economía.pdf              # Informe del proyecto :contentReference[oaicite:9]{index=9}
