import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm
import os

# --- Crear carpeta para resultados ---
os.makedirs("models_forecast", exist_ok=True)

# --- Cargar dataset ---
df_vivienda = pd.read_csv("datasets/datos_unidos_meses.csv", parse_dates=["year"])

# --- Preparación de datos nacionales ---
numeric_cols = ["precio", "IPC", "edad_media", "mano_obra",
                "precio_Acero", "precio_Aluminio", "precio_Cemento",
                "precio_Ceramica", "precio_Cobre", "precio_Energía",
                "precio_Ligantes", "precio_Madera", "num_hipotecas", "num_inmigracion"]

df_nacional = df_vivienda.groupby("year")[numeric_cols].mean().reset_index()
df_nacional.set_index("year", inplace=True)

# --- Selección de variables ---
target = "precio"
exog_vars = ["IPC", "mano_obra", "precio_Acero", "precio_Cemento", "precio_Madera", "num_hipotecas"]
df_nacional = df_nacional[[target] + exog_vars].dropna()

# --- Autoajuste SARIMAX ---
auto_model = pm.auto_arima(df_nacional[target],
                           exogenous=df_nacional[exog_vars],
                           seasonal=True, m=4,
                           stepwise=True, trace=True,
                           suppress_warnings=True)
order = auto_model.order
seasonal_order = auto_model.seasonal_order
print("Parámetros SARIMAX seleccionados automáticamente:")
print(f"Order: {order}, Seasonal Order: {seasonal_order}")

# --- Ajuste modelo SARIMAX ---
model = SARIMAX(df_nacional[target],
                exog=df_nacional[exog_vars],
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False)
sarimax_result = model.fit(disp=False)

# --- División en train/test ---
forecast_horizon = 12  # últimos 12 trimestres como test
train = df_nacional.iloc[:-forecast_horizon]
test = df_nacional.iloc[-forecast_horizon:]

# --- Predicción histórica sobre test (superposición con datos reales) ---
pred_test = sarimax_result.get_prediction(start=train.index[-1],  # desde último dato de train
                                          end=df_nacional.index[-1],
                                          exog=df_nacional[exog_vars].iloc[-forecast_horizon:])
pred_mean_test = pred_test.predicted_mean
pred_ci_test = pred_test.conf_int()

# --- Gráfica 1: Comparación predicción vs datos reales ---
plt.figure(figsize=(12,6))
plt.plot(df_nacional.index, df_nacional[target], label="Histórico")
plt.plot(pred_mean_test.index, pred_mean_test, label="Predicción Test", color="red")
plt.fill_between(pred_ci_test.index, pred_ci_test.iloc[:,0], pred_ci_test.iloc[:,1], color="pink", alpha=0.3)
plt.title("Predicción vs realidad - Precio de la vivienda (SARIMAX)")
plt.xlabel("Fecha")
plt.ylabel("Precio €/m²")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("models_forecast/sarimax_prediccion_vs_real.png", dpi=300)
plt.show()

# --- Predicción futura acoplada ---
future_horizon = 16  # trimestres (4 años)

# Extrapolación lineal de exógenas a partir de los últimos 4 trimestres
last_values = df_nacional[exog_vars].iloc[-4:]
slopes = last_values.diff().mean()  # pendiente media
future_exog_list = []
current_values = last_values.iloc[-1].copy()
for _ in range(future_horizon):
    current_values = current_values + slopes
    future_exog_list.append(current_values.copy())
exog_future = pd.DataFrame(future_exog_list, columns=exog_vars)

# Generar índice futuro
last_date = df_nacional.index[-1]
future_index = pd.date_range(start=last_date + pd.offsets.QuarterBegin(), periods=future_horizon, freq='Q')

# Predicción SARIMAX futura
pred_future = sarimax_result.get_forecast(steps=future_horizon, exog=exog_future)
pred_mean_future = pd.Series(pred_future.predicted_mean.values, index=future_index)
pred_ci_future = pred_future.conf_int()
pred_ci_future.index = future_index

# --- Gráfica 2: Predicción futura acoplada ---
plt.figure(figsize=(12,6))
plt.plot(df_nacional.index, df_nacional[target], label="Histórico")
plt.plot(pred_mean_future.index, pred_mean_future, label="Predicción Futura SARIMAX", color="green")
plt.fill_between(pred_ci_future.index, pred_ci_future.iloc[:,0], pred_ci_future.iloc[:,1],
                 color="lightgreen", alpha=0.3, label="Intervalo ±95%")
plt.title("Predicción futura del precio de la vivienda - España (SARIMAX)")
plt.xlabel("Fecha")
plt.ylabel("Precio €/m²")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("models_forecast/sarimax_prediccion_futura_acoplada.png", dpi=300)
plt.show()

# --- Guardar modelo SARIMAX ---
sarimax_result.save("models_forecast/sarimax_model.pkl")
print("SARIMAX entrenado. Se generaron dos imágenes y el modelo se guardó en 'models_forecast/'")
