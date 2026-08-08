import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path
from statsmodels.stats.outliers_influence import variance_inflation_factor

# =========================================================
# RUTAS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "rent4you_ventas_preprocesado.csv"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data"
    / "rent4you_caracteristicas_seleccionadas.csv"
)

print("=" * 65)
print("SELECCION DE CARACTERISTICAS - RENT4YOU")
print("=" * 65)

# =========================================================
# 1. CARGAR DATASET PREPROCESADO
# =========================================================

df = pd.read_csv(INPUT_FILE)

print("\n1. DATASET PREPROCESADO")
print(f"Registros: {len(df)}")
print(f"Columnas: {len(df.columns)}")

print("\nColumnas disponibles:")
print(df.columns.tolist())

# =========================================================
# 2. SELECCION DE VARIABLES NUMERICAS
# =========================================================

variables_numericas = [
    "edad_cliente",
    "dias_alquiler",
    "precio_dia",
    "descuento",
    "mes",
    "ingreso_neto"
]

datos = df[variables_numericas].copy()

print("\n2. VARIABLES CANDIDATAS")
for variable in variables_numericas:
    print(f"- {variable}")

# =========================================================
# 3. ANALISIS DE CORRELACION
# =========================================================

print("\n3. MATRIZ DE CORRELACION")

correlacion = datos.corr()

print(correlacion.round(3))

print("\nCorrelacion con ingreso_neto:")

correlacion_objetivo = (
    correlacion["ingreso_neto"]
    .drop("ingreso_neto")
    .abs()
    .sort_values(ascending=False)
)

print(correlacion_objetivo.round(3))

# =========================================================
# 4. REGRESION LINEAL MULTIPLE
# =========================================================

print("\n4. MODELO ESTADISTICO - REGRESION LINEAL MULTIPLE")

X = datos[
    [
        "edad_cliente",
        "dias_alquiler",
        "precio_dia",
        "descuento",
        "mes"
    ]
]

y = datos["ingreso_neto"]

# Agregar constante al modelo
X_modelo = sm.add_constant(X)

modelo = sm.OLS(y, X_modelo).fit()

print(modelo.summary())

# =========================================================
# 5. P-VALORES
# =========================================================

print("\n5. SIGNIFICANCIA ESTADISTICA")

resultados = pd.DataFrame({
    "Caracteristica": modelo.params.index,
    "Coeficiente": modelo.params.values,
    "P_Valor": modelo.pvalues.values
})

resultados = resultados[
    resultados["Caracteristica"] != "const"
]

resultados["Significativa_005"] = (
    resultados["P_Valor"] < 0.05
)

print(
    resultados
    .sort_values("P_Valor")
    .to_string(index=False)
)

# =========================================================
# 6. VIF - MULTICOLINEALIDAD
# =========================================================

print("\n6. FACTOR DE INFLACION DE VARIANZA (VIF)")

X_vif = X.astype(float)

vif = pd.DataFrame()

vif["Caracteristica"] = X_vif.columns

vif["VIF"] = [
    variance_inflation_factor(
        X_vif.values,
        i
    )
    for i in range(X_vif.shape[1])
]

print(vif.round(3).to_string(index=False))

# =========================================================
# 7. SELECCION FINAL
# =========================================================

# Seleccionamos características estadísticamente significativas.
seleccionadas = resultados.loc[
    resultados["P_Valor"] < 0.05,
    "Caracteristica"
].tolist()

# Si el dataset pequeño no produce suficientes variables
# significativas, conservamos las dos variables con mayor
# correlación absoluta con la variable objetivo.
if len(seleccionadas) < 2:

    seleccionadas = (
        correlacion_objetivo
        .head(2)
        .index
        .tolist()
    )

print("\n7. CARACTERISTICAS SELECCIONADAS")

for variable in seleccionadas:
    print(f"- {variable}")

# =========================================================
# 8. GENERAR DATASET FINAL
# =========================================================

columnas_salida = (
    ["id_alquiler", "sucursal", "tipo_vehiculo"]
    + seleccionadas
    + ["ingreso_neto"]
)

# Evitar columnas repetidas
columnas_salida = list(
    dict.fromkeys(columnas_salida)
)

df_final = df[columnas_salida].copy()

df_final.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n8. DATASET CON CARACTERISTICAS SELECCIONADAS")

print(df_final.head(10).to_string(index=False))

print("\nArchivo generado:")
print(OUTPUT_FILE)

print("\nSELECCION DE CARACTERISTICAS FINALIZADA CORRECTAMENTE")