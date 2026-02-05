import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import geopandas as gpd

# --- Crear carpeta para guardar imágenes ---
os.makedirs("images_analysis", exist_ok=True)

# --- Cargar datasets ---
df_vivienda = pd.read_csv("datasets/datos_unidos_meses.csv", parse_dates=["year"])
df_edades = pd.read_csv("datasets/df_mineria_datos_edades.csv", parse_dates=["year"])
df_geo_vivienda = pd.read_csv("datasets/df_mineria_datos_vivienda.csv", parse_dates=["year"])

# --- Limpieza de columnas numéricas ---
numeric_cols = ["precio", "IPC", "edad_media", "mano_obra", "precio_Acero", "precio_Aluminio",
                "precio_Cemento", "precio_Ceramica", "precio_Cobre", "precio_Energía",
                "precio_Ligantes", "precio_Madera", "num_hipotecas", "num_inmigracion"]

for col in numeric_cols:
    if col in df_vivienda.columns:
        df_vivienda[col] = pd.to_numeric(df_vivienda[col], errors="coerce")

# --- Función auxiliar para limpiar nombres de archivos ---
import unicodedata
def clean_filename(name):
    nfkd = unicodedata.normalize("NFKD", name)
    return "".join([c for c in nfkd if not unicodedata.combining(c)]).replace(" ", "_").replace("/", "-")

# --- Precios materiales de construcción vs Precio vivienda ---
materiales = ["precio_Acero", "precio_Cemento", "precio_Madera"]
plt.figure(figsize=(12,6))
for mat in materiales:
    plt.plot(df_vivienda.groupby("year")[mat].mean(), label=mat)
plt.plot(df_vivienda.groupby("year")["precio"].mean(), color="black", linewidth=2, label="Precio vivienda")
plt.title("Evolución anual media: Precios de materiales vs Precio vivienda")
plt.xlabel("Fecha")
plt.ylabel("Valor €/m² o €/ton")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("images_analysis/materiales_vs_precio.png", dpi=300)
plt.close()

# --- Precio mano de obra vs Precio vivienda ---
plt.figure(figsize=(12,6))
plt.scatter(df_vivienda["mano_obra"], df_vivienda["precio"], alpha=0.6)
plt.title("Precio de la mano de obra vs Precio vivienda")
plt.xlabel("Precio mano de obra")
plt.ylabel("Precio vivienda €/m²")
plt.grid(True)
plt.tight_layout()
plt.savefig("images_analysis/mano_obra_vs_precio.png", dpi=300)
plt.close()

# --- Número de hipotecas vs Precio vivienda ---
plt.figure(figsize=(12,6))
plt.scatter(df_vivienda["num_hipotecas"], df_vivienda["precio"], alpha=0.6, color="green")
plt.title("Número de hipotecas vs Precio vivienda")
plt.xlabel("Número de hipotecas")
plt.ylabel("Precio vivienda €/m²")
plt.grid(True)
plt.tight_layout()
plt.savefig("images_analysis/hipotecas_vs_precio.png", dpi=300)
plt.close()

# --- Mapas coropléticos ---
# Convertir geometría a GeoDataFrame
df_geo_vivienda_gpd = gpd.GeoDataFrame(df_geo_vivienda, geometry=gpd.GeoSeries.from_wkt(df_geo_vivienda["geometry"]))
df_geo_vivienda_gpd.crs = "EPSG:4326"

# Precio medio por comunidad
df_precio_comunidad = df_vivienda.groupby("comunidad")["precio"].mean().reset_index()
df_mapa_precio = df_geo_vivienda_gpd.merge(df_precio_comunidad, left_on="name", right_on="comunidad")
plt.figure(figsize=(10,10))
df_mapa_precio.plot(column="precio", cmap="OrRd", legend=True, edgecolor="black")
plt.title("Mapa coroplético: Precio medio vivienda por comunidad")
plt.axis("off")
plt.tight_layout()
plt.savefig("images_analysis/mapa_precio_comunidad.png", dpi=300)
plt.close()

# Edad media por comunidad (mapa)
df_edad_comunidad = df_edades.groupby("name")["edad_media"].mean().reset_index()
df_mapa_edad = df_geo_vivienda_gpd.merge(df_edad_comunidad, left_on="name", right_on="name")
plt.figure(figsize=(10,10))
df_mapa_edad.plot(column="edad_media", cmap="Blues", legend=True, edgecolor="black")
plt.title("Mapa coroplético: Edad media por comunidad")
plt.axis("off")
plt.tight_layout()
plt.savefig("images_analysis/mapa_edad_comunidad.png", dpi=300)
plt.close()