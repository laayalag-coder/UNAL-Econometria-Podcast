# %%

import warnings
warnings.filterwarnings("ignore")  # Oculta avisos técnicos menores para mantener limpia la consola

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib.pyplot as plt

# Importamos los 4 estimadores de datos panel desde linearmodels:
# - PooledOLS: Mínimos Cuadrados Ordinarios agrupados (MCO agrupado)
# - PanelOLS: Efectos Fijos (EF), con opción de efectos individuales y/o de tiempo
# - RandomEffects: Efectos Aleatorios (EA) mediante transformación GLS (Swamy-Arora)
# - FirstDifferenceOLS: Primeras Diferencias (PD)
from linearmodels.panel import (
    PooledOLS,
    PanelOLS,
    RandomEffects,
    FirstDifferenceOLS
)

# %%
import os

# ==============================================================================
# 1. CONFIGURACIÓN DEL MODELO FINAL GANADOR
# ==============================================================================
ARCHIVO  = "modelo_final_gini_panel.xlsx"
HOJA     = "Panel_datos"
ID_COL   = "pais"
TIME_COL = "anio"
Y_COL    = "gini"
X_COLS   = ["part_mujeres", "educ_pea", "desempleo", "gasto_social", "brecha_ing"]

# ==============================================================================
# 2. CARGA, CRUCE CON DESEMPLEO (CEPALSTAT) Y CREACIÓN DEL PANEL
# ==============================================================================
def buscar_archivo(nombre_archivo):
    """Localiza el Excel en la carpeta actual o dentro de sus subcarpetas."""
    for base in [".", ".."]:
        for raiz, _, archivos in os.walk(base):
            if nombre_archivo in archivos:
                return os.path.join(raiz, nombre_archivo)
    return None

def limpiar_pais(serie):
    """Estandariza nombres de países quitando aclaraciones entre paréntesis."""
    return serie.astype(str).str.replace(r"\s*\(.*?\)", "", regex=True).str.strip()

# Cargamos la base principal (que ya contiene gini, part_mujeres, educ_pea, gasto_social y brecha_ing)
df_raw = pd.read_excel(buscar_archivo(ARCHIVO), sheet_name=HOJA)
df_raw[TIME_COL] = df_raw[TIME_COL].astype(int)

# Cargamos desocupacion.xlsx desde CEPALSTAT (Ambos sexos) y lo unimos por (pais, anio)
raw_des = pd.read_excel(buscar_archivo("desocupacion.xlsx"), sheet_name="datos")
raw_des = raw_des[raw_des["Sexo__ESTANDAR"] == "Ambos sexos"].copy()
raw_des["pais"] = limpiar_pais(raw_des["País__ESTANDAR"])
raw_des["anio"] = pd.to_numeric(raw_des["Años__ESTANDAR"], errors="coerce")
raw_des["desempleo"] = pd.to_numeric(raw_des["value"], errors="coerce")
raw_des = raw_des[["pais", "anio", "desempleo"]].dropna().drop_duplicates(subset=["pais", "anio"])
raw_des["anio"] = raw_des["anio"].astype(int)

df_raw = df_raw.merge(raw_des, on=[ID_COL, TIME_COL], how="left")

# Limpiamos faltantes en las variables finales y ordenamos por (país, año)
df = df_raw[[ID_COL, TIME_COL, Y_COL] + X_COLS].dropna().copy()
df = df.sort_values([ID_COL, TIME_COL]).reset_index(drop=True)
panel = df.set_index([ID_COL, TIME_COL])
# ==============================================================================
# 3. DIAGNÓSTICO DE DIMENSIONES, BALANCE Y VARIACIÓN
# Lógica: verificamos cuántos países (n) y años (T) hay, si todos los países
# tienen el mismo número de observaciones (panel balanceado vs. desbalanceado)
# y si alguna X es constante en el tiempo (en cuyo caso EF y PD no pueden estimarla).
# ==============================================================================
n_paises    = panel.index.get_level_values(ID_COL).nunique()
t_anios     = panel.index.get_level_values(TIME_COL).nunique()
n_obs       = len(panel)
conteo_pais = panel.groupby(level=ID_COL).size()  # Cuenta cuántas filas tiene cada país
balanceado  = (conteo_pais == t_anios).all()

print("=== 1. DIMENSIONES DEL PANEL ===")
print(f"Países (n): {n_paises} | Años (T): {t_anios} | Observaciones (N): {n_obs}")
print(f"¿Panel balanceado?: {'Sí' if balanceado else 'No'} (mín={conteo_pais.min()}, máx={conteo_pais.max()} obs/país)")

# groupby().nunique().max() == 1 detecta si una variable nunca cambia dentro de cada país
# (o entre países en un mismo año). Equivalente a pvar() en R.
sin_var_tiempo = [c for c in X_COLS if df.groupby(ID_COL)[c].nunique().max() == 1]
sin_var_indiv  = [c for c in X_COLS if df.groupby(TIME_COL)[c].nunique().max() == 1]
print(f"Variables constantes en el tiempo (EF y PD las absorben): {sin_var_tiempo}")
print(f"Variables constantes entre países: {sin_var_indiv}")

# %%
# ==============================================================================
# 4. ESTADÍSTICAS DESCRIPTIVAS Y MULTICOLINEALIDAD (VIF)
# Lógica: antes de correr regresiones, revisamos escalas y dispersión de cada
# variable, y calculamos el VIF (Factor de Inflación de la Varianza) para descartar
# multicolinealidad fuerte entre regresoras (como regla práctica, VIF < 10 es sano).
# ==============================================================================
vars_tabla = [Y_COL] + X_COLS

# sm.add_constant() agrega una columna de 1s (intercepto), requisito indispensable
# para que variance_inflation_factor() calcule correctamente el R² auxiliar de cada X.
X_vif = sm.add_constant(df[X_COLS])
vifs = {
    col: variance_inflation_factor(X_vif.values, i + 1)  # i+1 salta la columna 0 (constante)
    for i, col in enumerate(X_COLS)
}

filas = []
for v in vars_tabla:
    s = df[v]
    filas.append({
        "Variable":   v,
        "N":          int(s.count()),
        "Media":      round(s.mean(), 3),
        "Desv. Est.": round(s.std(), 3),
        "Mínimo":     round(s.min(), 3),
        "Mediana":    round(s.median(), 3),
        "Máximo":     round(s.max(), 3),
        "VIF":        f"{vifs[v]:.2f}" if v in vifs else "—"
    })

desc_df = pd.DataFrame(filas).set_index("Variable")
print("\n=== 2. ESTADÍSTICAS DESCRIPTIVAS Y VIF ===")
print(desc_df.to_string())
# %%
# ==============================================================================
# 1. DEFINICIÓN DE MATRICES Y ESTIMACIÓN DE LOS MODELOS DE PANEL
# Lógica: estimamos los 4 modelos estándar del curso + EF con efectos de año para
# comparar cómo cambian los coeficientes al controlar por la heterogeneidad fija
# de cada país (a_i) y por choques temporales comunes a toda la región.
#
# Sobre los errores estándar:
# En todos los modelos usamos cov_type="clustered" y cluster_entity=True.
# Esta opción calcula errores estándar agrupados por país (equivalente a
# vcovHC(..., method="arellano") en R), permitiendo heterocedasticidad y
# autocorrelación arbitraria dentro de un mismo país a lo largo del tiempo.
# ==============================================================================
y = panel[Y_COL]
X = sm.add_constant(panel[X_COLS])  # Incluye intercepto (necesario en MCO, EF y EA)
X_sin_const = panel[X_COLS]         # Sin intercepto para PD (al restar t - (t-1), beta_0 se anula)

# 1. MCO agrupado: ignora la estructura de panel (asume que no existe a_i o que no importa)
res_mco = PooledOLS(y, X).fit(cov_type="clustered", cluster_entity=True)

# 2. Efectos Fijos (EF): entity_effects=True aplica la transformación intragrupal
#    (resta la media de cada país) para eliminar a_i. drop_absorbed=True evita errores
#    si alguna variable resulta constante en el tiempo.
res_ef = PanelOLS(y, X, entity_effects=True, drop_absorbed=True).fit(
    cov_type="clustered", cluster_entity=True
)

# 3. Efectos Aleatorios (EA): aplica MCG factibles (cuasi-diferenciación usando theta_i).
#    Es más eficiente que EF solo si Cov(X_it, a_i) = 0.
res_ea = RandomEffects(y, X).fit(cov_type="clustered", cluster_entity=True)

# 4. Primeras Diferencias (PD): estima MCO sobre (y_it - y_i,t-1) y (X_it - X_i,t-1),
#    eliminando a_i por resta directa. linearmodels solo diferencia años consecutivos.
res_pd = FirstDifferenceOLS(y, X_sin_const).fit(
    cov_type="clustered", cluster_entity=True
)

# 5. EF + año: activa además time_effects=True para incluir dummies por año y absorber
#    choques comunes a todos los países (ej. pandemia 2020 o ciclo global de commodities).
res_ef_anio = PanelOLS(y, X, entity_effects=True, time_effects=True, drop_absorbed=True).fit(
    cov_type="clustered", cluster_entity=True
)

# %%
# ==============================================================================
# 2. CONSTRUCCIÓN DE LA TABLA COMPARATIVA EN ESPAÑOL
# Lógica: en lugar de imprimir el resumen en inglés de linearmodels, creamos dos
# funciones auxiliares que extraen coeficientes (.params), errores estándar
# (.std_errors), p-valores (.pvalues) y R² de cada modelo en formato académico.
# ==============================================================================
def _estrellas(p):
    """Convierte el p-valor en asteriscos estándar de significancia estadística."""
    if p < 0.01:
        return "***"
    elif p < 0.05:
        return "**"
    elif p < 0.10:
        return "*"
    return ""

def construir_tabla_comparativa(modelos_dict, variables, n_entidades):
    """Arma un DataFrame comparativo con coeficientes, EE entre paréntesis y estadísticos."""
    indices = []
    columnas = {nombre: [] for nombre in modelos_dict}

    for var in variables:
        indices.extend([var, "  (EE)"])
        for nombre, res in modelos_dict.items():
            if var in res.params.index:
                coef = res.params[var]
                ee   = res.std_errors[var]
                pval = res.pvalues[var]
                columnas[nombre].append(f"{coef:.4f}{_estrellas(pval)}")
                columnas[nombre].append(f"({ee:.4f})")
            else:
                columnas[nombre].append("—")
                columnas[nombre].append("")

    indices.extend(["Observaciones", "Países", "R²"])
    for nombre, res in modelos_dict.items():
        columnas[nombre].append(str(int(res.nobs)))
        columnas[nombre].append(str(int(n_entidades)))
        # En EF y EF + año reportamos .rsquared_within (proporción de variación explicada
        # dentro de cada país a lo largo del tiempo, sin inflar el R² por las dummies de país)
        r2 = res.rsquared_within if nombre == "EF" else res.rsquared
        columnas[nombre].append(f"{r2:.4f}")

    return pd.DataFrame(columnas, index=indices)

tabla_modelos = construir_tabla_comparativa(
    {
        "MCO agrupado": res_mco,
        "EF":           res_ef,
        "EA":           res_ea,
        "PD":           res_pd,
        "EF + año":     res_ef_anio,
    },
    variables=X_COLS,
    n_entidades=n_paises
)

print("=== TABLA COMPARATIVA DE MODELOS DE PANEL ===")
print(tabla_modelos.to_string())
print("\nNotas: Errores estándar agrupados por país entre paréntesis.")
print("Significancia: *** p<0.01, ** p<0.05, * p<0.10. En EF y EF + año se reporta el R² intragrupal.")
# %%
# ==============================================================================
# PREPARACIÓN: ESTIMACIONES CLÁSICAS SIN AJUSTE DE COVARIANZA
# Lógica: las pruebas clásicas de libro (Test F de efectos fijos, LM de Breusch-Pagan
# y Hausman clásico) están formuladas teóricamente bajo homocedasticidad e independencia
# serial. Por eso ajustamos primero las versiones cov_type="unadjusted" únicamente para
# calcular esos estadísticos, y luego aplicamos el Test de Mundlak que SÍ es robusto.
# ==============================================================================
res_mco_hom     = PooledOLS(y, X).fit(cov_type="unadjusted")
res_ef_hom      = PanelOLS(y, X, entity_effects=True, drop_absorbed=True).fit(cov_type="unadjusted")
res_ea_hom      = RandomEffects(y, X).fit(cov_type="unadjusted")
res_ef_anio_hom = PanelOLS(y, X, entity_effects=True, time_effects=True, drop_absorbed=True).fit(cov_type="unadjusted")

# ==============================================================================
# 1. TEST F DE EFECTOS INDIVIDUALES (EF vs. MCO agrupado)
# Lógica: evalúa si las diferencias fijas entre países (a_i) son conjuntamente
# distintas de cero. .f_pooled es un atributo que linearmodels calcula automáticamente
# al estimar EF. Si p < 0.05, hay heterogeneidad por país y se descarta MCO agrupado.
# ==============================================================================
print("=== 1. TEST F DE EFECTOS INDIVIDUALES (EF vs. MCO agrupado) ===")
print(f"Estadístico F = {res_ef_hom.f_pooled.stat:.4f} | p-valor = {res_ef_hom.f_pooled.pval:.6f}")
print("-> Decisión:", "Se rechaza H0 (hay efectos individuales; descartar MCO agrupado)" if res_ef_hom.f_pooled.pval < 0.05 else "No se rechaza H0")

# ==============================================================================
# 2. TEST LM DE BREUSCH-PAGAN (EA vs. MCO agrupado)
# Lógica: prueba H0: Var(a_i) = 0 usando los residuos de MCO agrupado (u_mco).
# Si los residuos de un mismo país tienden a tener siempre el mismo signo a lo largo
# del tiempo, la suma al cuadrado por país (sum_u_i**2) será grande y el estadístico LM
# rechazará H0. Usamos la fórmula de Baltagi & Li (1990), válida en paneles desbalanceados.
# ==============================================================================
print("\n=== 2. TEST LM DE BREUSCH-PAGAN (EA vs. MCO agrupado - Panel desbalanceado) ===")
u_mco   = res_mco_hom.resids
T_i     = u_mco.groupby(level=ID_COL).size()   # Número de años observados en cada país i
sum_u_i = u_mco.groupby(level=ID_COL).sum()    # Suma de residuos MCO dentro de cada país i

lm_bp = (len(u_mco)**2 / (2 * (T_i * (T_i - 1)).sum())) * (((sum_u_i**2).sum() / (u_mco**2).sum()) - 1)**2
p_bp  = 1 - stats.chi2.cdf(lm_bp, df=1)        # p-valor en cola derecha de Chi-cuadrado(1)

print(f"Estadístico LM = {lm_bp:.4f} | p-valor = {p_bp:.6f}")
print("-> Decisión:", "Se rechaza H0 (existen efectos individuales; descartar MCO agrupado)" if p_bp < 0.05 else "No se rechaza H0")

# ==============================================================================
# 3. TEST F DE EFECTOS TEMPORALES (EF + año vs. EF)
# Lógica: prueba F restringida vs. no restringida comparando la suma de residuos al
# cuadrado (SSR) de EF sin dummies de año (restringido) frente a EF + año (no restringido).
# H0: todas las dummies de año son conjuntamente iguales a cero.
# ==============================================================================
print("\n=== 3. TEST F DE EFECTOS TEMPORALES (EF + año vs. EF) ===")
ssr_ef      = float(np.sum(res_ef_hom.resids**2))
ssr_ef_anio = float(np.sum(res_ef_anio_hom.resids**2))
q_tiempo    = int(res_ef_hom.df_resid - res_ef_anio_hom.df_resid)  # Cantidad de dummies de año probadas
df_u        = int(res_ef_anio_hom.df_resid)                        # Grados de libertad del modelo amplio

F_tiempo = ((ssr_ef - ssr_ef_anio) / q_tiempo) / (ssr_ef_anio / df_u)
p_tiempo = 1 - stats.f.cdf(F_tiempo, q_tiempo, df_u)

print(f"F({q_tiempo}, {df_u}) = {F_tiempo:.4f} | p-valor = {p_tiempo:.6f}")
print("-> Decisión:", "Se rechaza H0 (incluir dummies de año)" if p_tiempo < 0.05 else "No se rechaza H0 (dummies de año no son conjuntamente significativas al 5%)")

# %%==============================================================================
# 4A. TEST DE HAUSMAN CLÁSICO (EF vs. EA)
# Lógica: compara la distancia entre los coeficientes de EF y EA ponderada por la
# diferencia de sus matrices de varianza-covarianza: H = (b_EF - b_EA)' (V_EF - V_EA)^-1 (b_EF - b_EA).
# H0: Cov(X_it, a_i) = 0 (EA es consistente y más eficiente).
# Limitación: pierde validez si hay autocorrelación serial o heterocedasticidad.
# ==============================================================================
print("\n=== 4A. TEST DE HAUSMAN CLÁSICO (EF vs. EA) ===")
comunes = [c for c in X_COLS if c in res_ef_hom.params.index and c in res_ea_hom.params.index]
b_diff  = (res_ef_hom.params[comunes] - res_ea_hom.params[comunes]).values
V_diff  = (res_ef_hom.cov.loc[comunes, comunes] - res_ea_hom.cov.loc[comunes, comunes]).values

# np.linalg.pinv() usa la pseudoinversa para evitar errores numéricos si V_diff es casi singular
H_stat    = float(b_diff @ np.linalg.pinv(V_diff) @ b_diff)
p_hausman = 1 - stats.chi2.cdf(H_stat, df=len(comunes))
print(f"Chi2({len(comunes)}) = {H_stat:.4f} | p-valor = {p_hausman:.4f}")

# ==============================================================================
# 4B. TEST DE MUNDLAK / HAUSMAN ROBUSTO (Válido con errores agrupados por país)
# Lógica: para probar si a_i está correlacionado con las X_it sin asumir homocedasticidad,
# incluimos el promedio temporal de cada X por país (x̄_i) en una regresión con errores
# agrupados y hacemos una prueba de Wald conjunta sobre esos promedios.
# Si los promedios por país son significativos (p < 0.05), hay correlación con a_i -> usar EF.
# ==============================================================================
print("\n=== 4B. TEST DE MUNDLAK / HAUSMAN ROBUSTO (EF vs. EA con errores agrupados) ===")
df_m = df.copy()
mean_cols = []
for c in comunes:
    mc = f"{c}_prom"
    # transform("mean") calcula el promedio del país y lo repite en todas las filas de ese país
    df_m[mc] = df_m.groupby(ID_COL)[c].transform("mean")
    mean_cols.append(mc)

panel_m = df_m.set_index([ID_COL, TIME_COL])
res_mundlak = PooledOLS(
    panel_m[Y_COL], sm.add_constant(panel_m[comunes + mean_cols])
).fit(cov_type="clustered", cluster_entity=True)

# Estadístico de Wald conjunto: W = gamma' * V(gamma)^-1 * gamma, donde gamma son los coefs de x̄_i
gamma   = res_mundlak.params[mean_cols].values
V_gamma = res_mundlak.cov.loc[mean_cols, mean_cols].values
W_mundlak      = float(gamma @ np.linalg.inv(V_gamma) @ gamma)
p_mundlak_chi2 = 1 - stats.chi2.cdf(W_mundlak, df=len(mean_cols))

# Versión F conservadora ajustada al número pequeño de países (n_paises - 1 grados de libertad)
F_mundlak   = W_mundlak / len(mean_cols)
p_mundlak_f = 1 - stats.f.cdf(F_mundlak, len(mean_cols), n_paises - 1)

print(f"Wald Chi2({len(mean_cols)}) = {W_mundlak:.4f} | p-valor = {p_mundlak_chi2:.4f}")
print(f"F conservador({len(mean_cols)}, {n_paises - 1}) = {F_mundlak:.4f} | p-valor = {p_mundlak_f:.4f}")
print("-> Decisión robusta:", "Se rechaza H0 -> ELEGIR EF (EA es inconsistente)" if p_mundlak_f < 0.05 else "No se rechaza H0 -> EA es consistente")

# %%==============================================================================
# 5. TEST DE WOOLDRIDGE DE AUTOCORRELACIÓN SERIAL (EF vs. PD)
# Lógica (Drukker, 2003): estimamos el modelo en primeras diferencias sin constante,
# guardamos los residuos (e_it) y regresamos e_it contra su rezago (e_i,t-1) con errores
# agrupados por país:
#   - Si NO hay autocorrelación en niveles (u_it), teóricamente Corr(Δu_it, Δu_i,t-1) = -0.5 (favorece EF).
#   - Si NO hay autocorrelación en diferencias (Δu_it), teóricamente rho = 0 (favorece PD).
# ==============================================================================
print("\n=== 5. TEST DE WOOLDRIDGE DE AUTOCORRELACIÓN SERIAL (EF vs. PD) ===")
df_diff = df.groupby(ID_COL)[[Y_COL] + X_COLS].diff().dropna()  # diff() resta fila actual menos anterior por país
m_fd_w  = sm.OLS(df_diff[Y_COL], df_diff[X_COLS]).fit()

df_diff["e"]        = m_fd_w.resid
df_diff[ID_COL]     = df.loc[df_diff.index, ID_COL]
df_diff["e_rezago"] = df_diff.groupby(ID_COL)["e"].shift(1)     # shift(1) trae el residuo del periodo anterior
df_wt = df_diff.dropna(subset=["e", "e_rezago"])

m_ar1 = sm.OLS(df_wt["e"], df_wt[["e_rezago"]]).fit(
    cov_type="cluster", cov_kwds={"groups": df_wt[ID_COL]}
)
rho_hat = m_ar1.params["e_rezago"]
se_rho  = m_ar1.bse["e_rezago"]
df_g    = df_wt[ID_COL].nunique() - 1

# Prueba t bilateral contra -0.5 (para EF) y contra 0.0 (para PD)
t_ef   = (rho_hat - (-0.5)) / se_rho
p_w_ef = 2 * stats.t.sf(np.abs(t_ef), df=df_g)  # stats.t.sf() da el área en la cola superior de la t-Student

t_pd   = rho_hat / se_rho
p_w_pd = 2 * stats.t.sf(np.abs(t_pd), df=df_g)

print(f"rho estimado en residuos en diferencias = {rho_hat:.4f} (EE = {se_rho:.4f})")
print(f"  H0 sin autocorrelación en EF (rho = -0.5): t = {t_ef:.4f} | p-valor = {p_w_ef:.6f}")
print(f"  H0 sin autocorrelación en PD (rho =  0.0): t = {t_pd:.4f} | p-valor = {p_w_pd:.6f}")
# %%
# Usamos los residuos idiosincráticos del modelo EF elegido
residuos_ef = res_ef_hom.resids

# ==============================================================================
# 1. TEST DE BREUSCH-PAGAN DE HETEROCEDASTICIDAD (SOBRE EF)
# Lógica: het_breuschpagan() regresa los residuos al cuadrado contra las variables X
# para evaluar si la varianza del error depende de las explicativas (H0: homocedasticidad).
# Si p < 0.05, hay heterocedasticidad y se confirma la necesidad de errores agrupados.
# ==============================================================================
print("=== 1. TEST DE BREUSCH-PAGAN DE HETEROCEDASTICIDAD (SOBRE EF) ===")
lm_het, p_het, _, _ = het_breuschpagan(residuos_ef.values, X.values)
print(f"Estadístico LM = {lm_het:.4f} | p-valor = {p_het:.6f}")
print("-> Decisión:", "Hay heterocedasticidad -> Mantener errores agrupados por país (Arellano)" if p_het < 0.05 else "No se rechaza homocedasticidad")

# ==============================================================================
# 2. TEST DE JARQUE-BERA DE NORMALIDAD (SOBRE EF)
# Lógica: stats.jarque_bera() evalúa si la asimetría y curtosis de los residuos
# coinciden con las de una distribución normal (H0: residuos normales).
# ==============================================================================
print("\n=== 2. TEST DE JARQUE-BERA DE NORMALIDAD (SOBRE EF) ===")
jb_stat, p_jb = stats.jarque_bera(residuos_ef.values)
print(f"Jarque-Bera = {jb_stat:.4f} | p-valor = {p_jb:.4f}")
print("-> Decisión:", "No se rechaza normalidad" if p_jb >= 0.05 else "Se rechaza normalidad (inferencia válida asintóticamente)")

# ==============================================================================
# 3. TABLA FINAL DEL MODELO PRINCIPAL (EF CON ERRORES AGRUPADOS)
# Lógica: presentamos la estimación final ya corregida por heterocedasticidad y
# autocorrelación (res_ef del Bloque 2), incluyendo intervalos de confianza al 95%
# extraídos con el método .conf_int().
# ==============================================================================
print("\n=== 3. MODELO PRINCIPAL: EF CON ERRORES AGRUPADOS POR PAÍS ===")
ic_95 = res_ef.conf_int()
tabla_ef_final = pd.DataFrame({
    "Coeficiente":   res_ef.params,
    "EE Agrupado":   res_ef.std_errors,
    "Estadístico t": res_ef.tstats,
    "p-valor":       res_ef.pvalues,
    "IC 95% inf":    ic_95["lower"],
    "IC 95% sup":    ic_95["upper"],
}).round(4)
print(tabla_ef_final.to_string())
print(f"\nR² intragrupal (EF): {res_ef.rsquared_within:.4f} | Observaciones: {int(res_ef.nobs)} | Países: {n_paises}")

# ==============================================================================
# 4. GRÁFICOS DE DIAGNÓSTICO DE NORMALIDAD (HISTOGRAMA Y Q-Q PLOT)
# Lógica: plt.subplots(1, 2) crea un lienzo con 1 fila y 2 columnas de gráficos.
# - Izquierda: histograma para inspeccionar simetría y valores atípicos.
# - Derecha: sm.qqplot(..., line="s") compara los cuantiles de tus residuos contra
#   una normal estandarizada; si los puntos siguen la línea roja, se ajusta a normalidad.
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

axes[0].hist(residuos_ef, bins=20, edgecolor="white", alpha=0.8)
axes[0].axvline(0, color="red", linestyle="--", linewidth=1)  # Línea vertical de referencia en cero
axes[0].set_title("Histograma de residuos (EF)")
axes[0].set_xlabel("Residuo idiosincrático")
axes[0].set_ylabel("Frecuencia")

sm.qqplot(residuos_ef, line="s", ax=axes[1])
axes[1].set_title("Gráfico Q-Q de residuos (EF)")

plt.tight_layout()  # Ajusta márgenes automáticamente para que los títulos no se superpongan
plt.show()
# %%
# ==============================================================================
# Todavía hay que revisar ciertas cosas


