import pandas as pd
import matplotlib.pyplot as plt
import os
import unicodedata
import math

# --- Función para limpiar nombres de archivo ---
def clean_filename(name):
    """
    Normaliza el nombre quitando acentos, eñes, espacios y /
    """
    nfkd = unicodedata.normalize("NFKD", name)
    return "".join([c for c in nfkd if not unicodedata.combining(c)]).replace(" ", "_").replace("/", "-")

# --- Cargar y limpiar datos ---
df = pd.read_csv("datasets/IPV_base2015_INE.csv", sep=";", decimal=",", dtype=str)
df.columns = ["Ambito", "CCAA", "Tipo_Vivienda", "Indicador", "Periodo", "Valor"]

# Convertir columna 'Valor' a numérico
df["Valor"] = pd.to_numeric(df["Valor"].str.replace(",", ".").str.strip(), errors="coerce")

# Filtrar solo el indicador "Índice" y tipo "General"
df_idx = df[(df["Indicador"] == "Índice") & (df["Tipo_Vivienda"] == "General")].copy()

# --- Convertir periodo (2025T2) a fecha ---
def periodo_to_date(periodo):
    year = int(periodo[:4])
    quarter = int(periodo[-1])
    month = quarter * 3
    return pd.to_datetime(f"{year}-{month}-01")

df_idx["Fecha"] = df_idx["Periodo"].apply(periodo_to_date)

# --- Crear carpeta para guardar imágenes ---
os.makedirs("images_INE", exist_ok=True)

# --- Gráfica Nacional (España) ---
nacional = df_idx[(df_idx["Ambito"] == "Nacional") & (df_idx["CCAA"].isna() | (df_idx["CCAA"] == ""))]

plt.figure(figsize=(10,6))
plt.plot(nacional["Fecha"], nacional["Valor"], marker="o", color="black", linewidth=2)
plt.title("Índice de Precios de Vivienda - España (General)")
plt.xlabel("Fecha")
plt.ylabel("Índice (Base 2015=100)")
plt.grid(True)
plt.tight_layout()
filename = clean_filename("España")
plt.savefig(f"images_INE/{filename}.png", dpi=300)
plt.close()

# --- Gráficas individuales por Comunidades Autónomas ---
for ccaa in df_idx["CCAA"].dropna().unique():
    sub = df_idx[df_idx["CCAA"] == ccaa]
    if not sub.empty:
        plt.figure(figsize=(10,6))
        plt.plot(sub["Fecha"], sub["Valor"], marker="o")
        plt.title(f"Índice de Precios de Vivienda - {ccaa}")
        plt.xlabel("Fecha")
        plt.ylabel("Índice (Base 2015=100)")
        plt.grid(True)
        plt.tight_layout()
        filename = clean_filename(ccaa)
        plt.savefig(f"images_INE/{filename}.png", dpi=300)
        plt.close()


# --- Gráficas globales con subplots ---
ccaas = df_idx["CCAA"].dropna().unique()
num_ccaas = len(ccaas)
ccaas_por_grafica = 10  # Ajusta cuántas por imagen

for i in range(0, num_ccaas, ccaas_por_grafica):
    sub_ccaas = ccaas[i:i+ccaas_por_grafica]
    n_subplots = len(sub_ccaas)
    n_cols = 2  # columnas de subplots
    n_rows = math.ceil(n_subplots / n_cols)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows*3), sharex=True, sharey=True)
    axes = axes.flatten()
    
    for j, ccaa in enumerate(sub_ccaas):
        sub = df_idx[df_idx["CCAA"] == ccaa]
        axes[j].plot(sub["Fecha"], sub["Valor"], marker="o")
        axes[j].set_title(ccaa, fontsize=10)
        axes[j].grid(True)
    
    # Quitar ejes vacíos
    for k in range(n_subplots, len(axes)):
        fig.delaxes(axes[k])
    
    fig.suptitle("Índice de Precios de Vivienda por Comunidad Autónoma", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Guardar la imagen global
    filename = f"Global_CCAA_{i+1}_{i+n_subplots}.png"
    plt.savefig(f"images_INE/{filename}", dpi=300)
    plt.close()
