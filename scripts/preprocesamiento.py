import pandas as pd
from pathlib import Path

# Rutas del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "rent4you_ventas_raw.csv"
OUTPUT_FILE = BASE_DIR / "data" / "rent4you_ventas_preprocesado.csv"

print("=" * 55)
print("PREPROCESAMIENTO DE DATOS - RENT4YOU")
print("=" * 55)

# 1. Cargar dataset
df = pd.read_csv(INPUT_FILE)

print("\n1. DATASET ORIGINAL")
print(f"Registros: {len(df)}")
print(f"Columnas: {len(df.columns)}")

# 2. Diagnóstico
print("\n2. DIAGNOSTICO DE CALIDAD")
print("\nValores nulos:")
print(df.isnull().sum())

print(f"\nRegistros duplicados: {df.duplicated().sum()}")

print("\nTipos de datos:")
print(df.dtypes)

# 3. Eliminar duplicados
df = df.drop_duplicates(subset=["id_alquiler"])

# 4. Normalizar texto
df["sucursal"] = (
    df["sucursal"]
    .astype(str)
    .str.strip()
    .str.title()
)

df["tipo_vehiculo"] = (
    df["tipo_vehiculo"]
    .astype(str)
    .str.strip()
    .str.title()
)

# 5. Convertir y validar fechas
df["fecha_alquiler"] = pd.to_datetime(
    df["fecha_alquiler"],
    errors="coerce"
)

# 6. Convertir columnas numéricas
columnas_numericas = [
    "edad_cliente",
    "dias_alquiler",
    "precio_dia",
    "descuento"
]

for columna in columnas_numericas:
    df[columna] = pd.to_numeric(df[columna], errors="coerce")

# 7. Validar rangos
df.loc[
    ~df["edad_cliente"].between(18, 100),
    "edad_cliente"
] = pd.NA

df.loc[df["dias_alquiler"] <= 0, "dias_alquiler"] = pd.NA
df.loc[df["precio_dia"] < 0, "precio_dia"] = pd.NA

df.loc[
    ~df["descuento"].between(0, 1),
    "descuento"
] = pd.NA

# 8. Imputar valores numéricos inválidos/nulos con mediana
for columna in columnas_numericas:
    df[columna] = df[columna].fillna(df[columna].median())

# 9. Eliminar registros con fecha inválida
df = df.dropna(subset=["fecha_alquiler"])

# 10. Crear variables derivadas
df["anio"] = df["fecha_alquiler"].dt.year
df["mes"] = df["fecha_alquiler"].dt.month

df["ingreso_bruto"] = (
    df["dias_alquiler"] * df["precio_dia"]
)

df["ingreso_neto"] = (
    df["ingreso_bruto"] * (1 - df["descuento"])
).round(2)

# 11. Guardar dataset preprocesado
df.to_csv(OUTPUT_FILE, index=False)

print("\n3. RESULTADO DEL PREPROCESAMIENTO")
print(f"Registros finales: {len(df)}")
print(f"Duplicados finales: {df.duplicated().sum()}")
print(f"Valores nulos finales: {df.isnull().sum().sum()}")

print("\nSucursales normalizadas:")
print(df["sucursal"].value_counts())

print("\nTipos de vehiculo normalizados:")
print(df["tipo_vehiculo"].value_counts())

print("\n4. VISTA DEL DATASET LIMPIO")
print(df.head(10).to_string(index=False))

print("\nArchivo generado:")
print(OUTPUT_FILE)

print("\nPREPROCESAMIENTO FINALIZADO CORRECTAMENTE")