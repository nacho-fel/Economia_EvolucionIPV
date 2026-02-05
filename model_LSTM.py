import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import torch
from torch import nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --- Crear carpeta de resultados ---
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

# --- Variables objetivo y exógenas ---
target = "precio"
exog_vars = ["IPC", "mano_obra", "precio_Acero", "precio_Cemento", "precio_Madera", "num_hipotecas"]
df_nacional = df_nacional[[target] + exog_vars].dropna()

# --- Normalización ---
scaler_target = MinMaxScaler()
scaler_exog = MinMaxScaler()

scaled_target = scaler_target.fit_transform(df_nacional[[target]])
scaled_exog = scaler_exog.fit_transform(df_nacional[exog_vars])
scaled_data = np.column_stack([scaled_target, scaled_exog])

# --- Crear secuencias ---
def create_sequences(data, seq_len=6, target_idx=0):
    X, y = [], []
    for i in range(len(data)-seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len, target_idx])
    return np.array(X), np.array(y)

seq_len = 6
X, y = create_sequences(scaled_data, seq_len=seq_len, target_idx=0)

# --- División train/test ---
split = int(0.8*len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# --- Tensores ---
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1,1)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1,1)

# --- Modelo LSTM ---
class ImprovedLSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=30, num_layers=1, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 50)
        self.fc2 = nn.Linear(50, 1)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out

input_dim = X_train.shape[2]
model = ImprovedLSTMModel(input_dim)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=20, factor=0.5)

# --- Entrenamiento ---
epochs = 500
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    output = model(X_train_t)
    loss = criterion(output, y_train_t)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    
    # Validación
    model.eval()
    with torch.no_grad():
        val_output = model(X_test_t)
        val_loss = criterion(val_output, y_test_t)
    
    scheduler.step(val_loss)
    
    if (epoch+1) % 50 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {loss.item():.6f}, Val Loss: {val_loss.item():.6f}")

# --- Predicción acoplada 2020-2022 ---
mask_recent = (df_nacional.index >= "2020-01-01") & (df_nacional.index <= "2022-12-31")
df_recent = df_nacional[mask_recent]

start_idx = df_nacional.index.get_loc("2020-01-01")
last_seq_before = scaled_data[start_idx-seq_len:start_idx].copy()

future_preds_recent = []

for i in range(len(df_recent)):
    input_seq = torch.tensor(last_seq_before.reshape(1, seq_len, -1), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        pred = model(input_seq).numpy().flatten()[0]
    
    if i == 0:
        pred = scaled_data[start_idx, 0]
    
    next_row = last_seq_before[-1].copy()
    next_row[0] = pred
    if i < len(df_recent):
        next_row[1:] = scaled_data[start_idx + i, 1:]
    
    future_preds_recent.append(next_row.copy())
    last_seq_before = np.vstack([last_seq_before[1:], next_row])

future_preds_recent = np.array(future_preds_recent)
y_pred_recent_inv = scaler_target.inverse_transform(future_preds_recent[:, 0].reshape(-1, 1)).flatten()

# --- Guardar gráfica predicción acoplada 2020-2022 ---
plt.figure(figsize=(14,7))
plt.plot(df_nacional.index, df_nacional[target], label="Histórico", linewidth=2)
plt.plot(df_recent.index, y_pred_recent_inv, label="Predicción LSTM (2020-2022)", color="red", linewidth=2, marker='o', markersize=4)
plt.plot(df_recent.index, df_recent[target], label="Real 2020-2022", color="blue", linestyle="--", linewidth=2)
plt.title("Predicción LSTM 2020-2022")
plt.xlabel("Fecha")
plt.ylabel("Precio €/m²")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("models_forecast/lstm_prediccion_2020_2022.png", dpi=300)
plt.show()

# --- Predicción futura ---
future_horizon = 16
last_seq = scaled_data[-seq_len:].copy()
future_preds = []
last_exog_values = scaled_data[-1, 1:].copy()

for i in range(future_horizon):
    input_seq = torch.tensor(last_seq.reshape(1, seq_len, -1), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        pred = model(input_seq).numpy().flatten()[0]
    
    next_row = last_seq[-1].copy()
    next_row[0] = pred
    
    if i == 0:
        next_row[1:] = last_exog_values
    else:
        next_row[1:] = future_preds[-1][1:] * 1.01
    
    future_preds.append(next_row.copy())
    last_seq = np.vstack([last_seq[1:], next_row])

future_preds = np.array(future_preds)
future_preds_inv = scaler_target.inverse_transform(future_preds[:, 0].reshape(-1,1)).flatten()
last_historical_value = df_nacional[target].iloc[-1]
smoothing_factor = 0.3
future_preds_inv[0] = last_historical_value * smoothing_factor + future_preds_inv[0] * (1 - smoothing_factor)

future_index = pd.date_range(start=df_nacional.index[-1] + pd.offsets.MonthBegin(1), periods=future_horizon, freq='M')

# --- Guardar gráfica predicción futura ---
plt.figure(figsize=(14,7))
plt.plot(df_nacional.index, df_nacional[target], label="Histórico", linewidth=2)
plt.plot(future_index, future_preds_inv, label="Predicción futura LSTM", color="green", linewidth=2, marker='s', markersize=4)
plt.plot([df_nacional.index[-1], future_index[0]], [df_nacional[target].iloc[-1], future_preds_inv[0]], color='green', linestyle='-', linewidth=2)
plt.title("Predicción futura acoplada - LSTM NARX Mejorado")
plt.xlabel("Fecha")
plt.ylabel("Precio €/m²")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("models_forecast/lstm_prediccion_futura.png", dpi=300)
plt.show()

# --- Guardar modelo y predicciones ---
torch.save({
    'model_state_dict': model.state_dict(),
    'scaler_target': scaler_target,
    'scaler_exog': scaler_exog,
    'seq_len': seq_len,
    'input_dim': input_dim
}, "models_forecast/improved_lstm_model.pth")

predictions_df = pd.DataFrame({
    'Fecha': future_index,
    'Prediccion': future_preds_inv
})
predictions_df.to_csv("models_forecast/future_predictions.csv", index=False)

print("Modelo entrenado y guardado en 'models_forecast/'.")
print("Se guardaron las gráficas de predicción histórica y futura.")
