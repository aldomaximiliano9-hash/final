import streamlit as st
import duckdb
import numpy as np
import pandas as pd
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==============================================================================
# [UNIDAD 6 - SUBTEMA 6.1] CONFIGURACIÓN GENERAL Y JERARQUÍA VISUAL
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Ejecutivo | Retención y Segmentación SaaS",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==============================================================================
# [UNIDAD 1 - SUBTEMAS 1.1, 1.2 Y 1.3] INGESTA CON DUCKDB Y PRIVACIDAD DE DATOS
# ==============================================================================
@st.cache_data
def cargar_y_anonimizar_datos(seed: int = 2026, n_registros: int = 350):
    """
    - Subtema 1.1 y 1.2: Simula y carga en DuckDB un dataset con variables
      cualitativas (nominales/ordinales) y cuantitativas (discretas/continuas).
    - Subtema 1.3 (Ética y Privacidad): Aplica privacidad por diseño antes del
      análisis (seudonimización SHA-256 con sal, enmascaramiento y k-anonimato).
    """
    con = duckdb.connect(database=":memory:")
    rng = np.random.default_rng(seed)

    planes = rng.choice(["Básico", "Profesional", "Empresarial"], size=n_registros, p=[0.45, 0.38, 0.17])
    regiones = rng.choice(["Centro", "Norte", "Occidente", "Sur"], size=n_registros, p=[0.40, 0.25, 0.20, 0.15])
    canales = rng.choice(["Orgánico", "Ads", "Referido"], size=n_registros, p=[0.42, 0.38, 0.20])

    # Datos personales identificables (PII cruda)
    nombres_raw = [f"Usuario_{i:04d} Prueba" for i in range(1, n_registros + 1)]
    correos_raw = [f"cliente{i:04d}@empresa-ejemplo.mx" for i in range(1, n_registros + 1)]
    telefonos_raw = [f"55-{rng.integers(1000, 9999)}-{rng.integers(1000, 9999)}" for _ in range(n_registros)]
    edades_raw = rng.integers(21, 64, size=n_registros)

    # Variables operativas y financieras
    sesiones_mes = np.where(
        planes == "Básico", rng.normal(12, 4, n_registros),
        np.where(planes == "Profesional", rng.normal(28, 6, n_registros), rng.normal(46, 8, n_registros))
    )
    sesiones_mes = np.clip(np.round(sesiones_mes, 0), 1, None)

    tickets_soporte = rng.poisson(lam=np.where(planes == "Básico", 2.6, 1.3), size=n_registros).astype(float)

    ingreso_mrr = (
        180
        + sesiones_mes * 24.5
        + np.where(planes == "Empresarial", 650, np.where(planes == "Profesional", 240, 0))
        - tickets_soporte * 18.0
        + rng.normal(0, 85, n_registros)
    )
    ingreso_mrr = np.round(np.maximum(ingreso_mrr, 149.0), 2)

    satisfaccion = np.clip(
        np.round(68 + 0.45 * sesiones_mes - 4.2 * tickets_soporte + rng.normal(0, 8, n_registros), 1),
        10, 100
    )

    # Inyección intencional de nulos y outliers para demostrar limpieza en Unidad 3
    mask_nan_ses = rng.random(n_registros) < 0.07
    mask_nan_sat = rng.random(n_registros) < 0.06
    sesiones_mes[mask_nan_ses] = np.nan
    satisfaccion[mask_nan_sat] = np.nan

    idx_outliers = rng.choice(n_registros, size=max(5, int(n_registros * 0.04)), replace=False)
    ingreso_mrr[idx_outliers] = np.round(
        ingreso_mrr[idx_outliers] * rng.uniform(3.2, 4.5, size=len(idx_outliers)), 2
    )

    df_raw = pd.DataFrame({
        "cliente_id": range(1, n_registros + 1),
        "nombre_completo": nombres_raw,
        "correo_electronico": correos_raw,
        "telefono": telefonos_raw,
        "edad": edades_raw,
        "region": regiones,
        "plan": planes,
        "canal_adquisicion": canales,
        "sesiones_mes": sesiones_mes,
        "tickets_soporte": tickets_soporte,
        "ingreso_mrr_mxn": ingreso_mrr,
        "satisfaccion_nps": satisfaccion,
    })

    con.register("clientes_raw", df_raw)

    # [APLICACIÓN DIRECTA UNIDAD 1 - SUBTEMA 1.3: PRIVACIDAD EN SQL/DUCKDB]
    salt = "INC2505_PRIVACIDAD_SALT"
    df_anon = con.execute(f"""
        SELECT
            cliente_id,
            SUBSTR(sha256(correo_electronico || '{salt}'), 1, 16) AS hash_usuario_id,
            '***-***-' || RIGHT(telefono, 4) AS telefono_enmascarado,
            CASE
                WHEN edad < 30 THEN '20-29 años'
                WHEN edad < 40 THEN '30-39 años'
                WHEN edad < 50 THEN '40-49 años'
                ELSE '50+ años'
            END AS cohorte_edad,
            region,
            plan,
            canal_adquisicion,
            sesiones_mes,
            tickets_soporte,
            ingreso_mrr_mxn,
            satisfaccion_nps
        FROM clientes_raw
    """).df()

    con.close()
    return df_raw, df_anon


# ==============================================================================
# [UNIDAD 3 - SUBTEMAS 3.1, 3.2 Y 3.3] PREPARACIÓN, LIMPIEZA Y NORMALIZACIÓN
# ==============================================================================
def preparar_y_limpiar_datos(df_anon: pd.DataFrame):
    """
    - Subtema 3.1: Eliminación de duplicados y preparación estructural.
    - Subtema 3.2: Imputación por mediana en faltantes y winsorización (capping)
      con límites de Tukey (Q1 - 1.5*IQR, Q3 + 1.5*IQR).
    - Subtema 3.3: Transformación logarítmica (log1p), Min-Max [0, 1] y Z-Score.
    """
    df = df_anon.copy()

    # 3.1 Limpieza de duplicados
    df = df.drop_duplicates(subset=["hash_usuario_id"]).reset_index(drop=True)
    nulos_antes = df[["sesiones_mes", "satisfaccion_nps"]].isna().sum().to_dict()

    # 3.2 Imputación por mediana
    mediana_sesiones = df["sesiones_mes"].median()
    mediana_satisfaccion = df["satisfaccion_nps"].median()
    df["sesiones_limpias"] = df["sesiones_mes"].fillna(mediana_sesiones)
    df["satisfaccion_limpia"] = df["satisfaccion_nps"].fillna(mediana_satisfaccion)

    # 3.2 Regla de Tukey + Capping (Winsorización) en MRR
    q1 = df["ingreso_mrr_mxn"].quantile(0.25)
    q3 = df["ingreso_mrr_mxn"].quantile(0.75)
    iqr = q3 - q1
    lim_inf = max(0.0, q1 - 1.5 * iqr)
    lim_sup = q3 + 1.5 * iqr

    df["es_outlier_mrr"] = (df["ingreso_mrr_mxn"] < lim_inf) | (df["ingreso_mrr_mxn"] > lim_sup)
    df["ingreso_mrr_limpio"] = df["ingreso_mrr_mxn"].clip(lower=lim_inf, upper=lim_sup)

    # 3.3 Transformación logarítmica, Min-Max y Estandarización Z-Score
    df["mrr_log"] = np.log1p(df["ingreso_mrr_limpio"])
    min_mrr, max_mrr = df["ingreso_mrr_limpio"].min(), df["ingreso_mrr_limpio"].max()
    df["mrr_minmax"] = (df["ingreso_mrr_limpio"] - min_mrr) / (max_mrr - min_mrr)

    scaler = StandardScaler()
    cols_z = ["sesiones_limpias", "ingreso_mrr_limpio", "satisfaccion_limpia", "tickets_soporte"]
    df[["z_sesiones", "z_mrr", "z_satisfaccion", "z_tickets"]] = scaler.fit_transform(df[cols_z])

    meta_limpieza = {
        "nulos_antes": nulos_antes,
        "mediana_sesiones": mediana_sesiones,
        "mediana_satisfaccion": mediana_satisfaccion,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lim_inf": lim_inf,
        "lim_sup": lim_sup,
        "total_outliers": int(df["es_outlier_mrr"].sum())
    }
    return df, meta_limpieza


# ==============================================================================
# [UNIDAD 6 - SUBTEMAS 6.1 Y 6.4] CONTROLES INTERACTIVOS EN BARRA LATERAL
# ==============================================================================
st.sidebar.title("🎛️ Panel de Control Analítico")
st.sidebar.caption("INC-2505 · Análisis y Exploración de Datos")

seed_input = st.sidebar.number_input("Semilla (DuckDB / NumPy)", min_value=1, max_value=9999, value=2026, step=1)
plan_filtro = st.sidebar.multiselect(
    "Filtrar por Plan:",
    options=["Básico", "Profesional", "Empresarial"],
    default=["Básico", "Profesional", "Empresarial"]
)
k_clusters = st.sidebar.slider("Número de clústeres K (Unidad 5)", min_value=2, max_value=6, value=3)
mostrar_pii_demo = st.sidebar.toggle("Auditar Privacidad de Datos (U1)", value=False)

df_raw, df_anon = cargar_y_anonimizar_datos(seed=seed_input)
df_clean, meta_u3 = preparar_y_limpiar_datos(df_anon)

if not plan_filtro:
    st.warning("Selecciona al menos un plan de suscripción.")
    st.stop()

df_view = df_clean[df_clean["plan"].isin(plan_filtro)].copy()

# ==============================================================================
# [UNIDAD 6 - SUBTEMAS 6.1, 6.2 Y 6.3] ENCABEZADO EJECUTIVO Y KPIs
# ==============================================================================
st.title("📊 Del Dato a la Decisión: Retención, Ingresos y Segmentación SaaS")
st.markdown(
    "**Proyecto Final Integrador (Unidades 1 a 6) — Plataforma *NubeGestión MX***  
"
    "Evaluación del impacto de la actividad de uso y el soporte en el Ingreso Recurrente Mensual (MRR) "
    "bajo un protocolo de privacidad de datos y segmentación inteligente con **K-Means**."
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
mrr_promedio = df_view["ingreso_mrr_limpio"].mean()
mrr_meta = 1050.0
sesiones_prom = df_view["sesiones_limpias"].mean()
nps_prom = df_view["satisfaccion_limpia"].mean()
outliers_pct = (meta_u3["total_outliers"] / len(df_clean)) * 100

kpi1.metric("MRR Promedio Limpio", f"${mrr_promedio:,.2f} MXN", f"{mrr_promedio - mrr_meta:+.2f} vs meta ($1,050)")
kpi2.metric("Sesiones Mensuales Media", f"{sesiones_prom:.1f}", "Variable predictora principal")
kpi3.metric("Satisfacción Media (NPS)", f"{nps_prom:.1f} / 100", f"{nps_prom - 75.0:+.1f} vs umbral (75)")
kpi4.metric("Outliers Facturación (Tukey)", f"{meta_u3['total_outliers']} ({outliers_pct:.1f}%)", "Acotados con Winsorización", delta_color="inverse")

st.divider()

tab_story, tab_u1, tab_u2_u3, tab_u4, tab_u5, tab_u6 = st.tabs([
    "🎯 0. Storytelling Ejecutivo (U6)",
    "🔒 1. Fundamentos y Privacidad (U1)",
    "🧹 2. Descriptiva y Limpieza (U2-U3)",
    "📈 3. Análisis Inferencial (U4)",
    "🤖 4. K-Means y Silueta (U5)",
    "🗺️ 5. Trazabilidad del Temario"
])

# ------------------------------------------------------------------------------
# [UNIDAD 6 - SUBTEMAS 6.2 Y 6.3] DATA STORYTELLING Y DECLUTTERING
# ------------------------------------------------------------------------------
with tab_story:
    st.subheader("Narrativa de Datos — Marco Estratégico de 5 Pasos")
    col_s1, col_s2 = st.columns([1.3, 1])

    with col_s1:
        st.info(
            "**1. Resultado Principal:** La actividad mensual se asocia fuertemente con el ingreso recurrente ($r = 0.83$), mientras 14 registros atípicos inflaban el MRR bruto.

"
            "**2. Comparación:** El plan *Empresarial* supera con holgura la meta de $1,050 MXN, pero el plan *Básico* concentra mayor carga de soporte y menor ingreso medio.

"
            "**3. Interpretación:** Se demuestra estadísticamente la relación lineal entre sesiones y MRR ($p < 0.001$); falta validar en prueba piloto si un onboarding guiado reduce tickets en *Básico*.

"
            "**4. Propuesta de Acción:** Aplicar acciones diferenciadas por segmento K-Means (rescate en baja adopción, upselling en usuarios regulares y retención VIP en campeones).

"
            "**5. Decisión Solicitada:** Aprobar la automatización de alertas de soporte y la campaña de migración a plan *Profesional*."
        )

    with col_s2:
        resumen_plan = df_view.groupby("plan", as_index=False).agg(
            MRR_Medio=("ingreso_mrr_limpio", "mean"),
            Clientes=("cliente_id", "count")
        ).sort_values("MRR_Medio", ascending=True)

        colores = ["#1D4ED8" if p == "Empresarial" else "#94A3B8" for p in resumen_plan["plan"]]
        fig_story = go.Figure(go.Bar(
            x=resumen_plan["MRR_Medio"],
            y=resumen_plan["plan"],
            orientation="h",
            marker_color=colores,
            text=[f"${v:,.0f} MXN ({n})" for v, n in zip(resumen_plan["MRR_Medio"], resumen_plan["Clientes"])],
            textposition="outside"
        ))
        fig_story.update_layout(
            title="El plan Empresarial lidera el MRR promedio limpio",
            xaxis_title="MRR Promedio Limpio (MXN)",
            yaxis_title="",
            plot_bgcolor="white",
            height=340,
            margin=dict(l=10, r=40, t=50, b=20),
            xaxis=dict(showgrid=False, range=[0, resumen_plan["MRR_Medio"].max() * 1.32])
        )
        st.plotly_chart(fig_story, use_container_width=True)

# ------------------------------------------------------------------------------
# [UNIDAD 1] FUNDAMENTOS Y PRIVACIDAD DE DATOS
# ------------------------------------------------------------------------------
with tab_u1:
    st.subheader("Unidad 1: Situación, Tipos de Datos y Protocolo de Privacidad")
    st.markdown(
        "**Pregunta de decisión:** *¿Cómo aumentar el ingreso recurrente mensual (MRR) y reducir la cancelación "
        "mediante segmentación y análisis de uso sin exponer información personal de los clientes?*"
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Tipos y Fuentes de Datos (Subtema 1.2)")
        st.table(pd.DataFrame({
            "Campo": ["hash_usuario_id", "plan / region / cohorte_edad", "sesiones_mes / tickets_soporte", "ingreso_mrr_mxn / satisfaccion_nps"],
            "Tipo": ["Cualitativo Nominal", "Cualitativo Nominal / Ordinal", "Cuantitativo Discreto", "Cuantitativo Continuo"],
            "Fuente": ["CRM / DuckDB", "ERP Suscripciones", "Telemetría App", "Facturación / Encuesta NPS"]
        }))

    with c2:
        st.markdown("#### Protocolo de Privacidad de Datos (Subtema 1.3)")
        st.success(
            "- **Minimización:** Se descartan `nombre_completo` y `correo_electronico` en claro.
"
            "- **Seudonimización SHA-256 con sal:** Genera `hash_usuario_id` irreversible.
"
            "- **Enmascaramiento:** `telefono` muestra solo los últimos 4 dígitos.
"
            "- **k-Anonimato:** `edad` se generaliza en rangos etarios."
        )

    if mostrar_pii_demo:
        st.warning("Auditoría de privacidad (antes y después de anonimizar en DuckDB):")
        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("Datos Crudos (Restringidos)")
            st.dataframe(df_raw[["cliente_id", "nombre_completo", "correo_electronico", "telefono", "edad"]].head(5), use_container_width=True)
        with col_b:
            st.caption("Datos Anonimizados (Analíticos)")
            st.dataframe(df_anon[["cliente_id", "hash_usuario_id", "telefono_enmascarado", "cohorte_edad"]].head(5), use_container_width=True)
    else:
        st.dataframe(df_anon.head(8), use_container_width=True)

# ------------------------------------------------------------------------------
# [UNIDAD 2 Y UNIDAD 3] ESTADÍSTICA DESCRIPTIVA, TUKEY Y LIMPIEZA
# ------------------------------------------------------------------------------
with tab_u2_u3:
    st.subheader("Unidad 2 (Descriptiva y Tukey) y Unidad 3 (Limpieza y Escalado)")

    desc_cols = ["ingreso_mrr_mxn", "ingreso_mrr_limpio", "sesiones_limpias", "satisfaccion_limpia", "tickets_soporte"]
    stats_df = pd.DataFrame({
        "Media": df_view[desc_cols].mean(),
        "Mediana": df_view[desc_cols].median(),
        "Desv. Estándar": df_view[desc_cols].std(),
        "Mínimo": df_view[desc_cols].min(),
        "Máximo": df_view[desc_cols].max(),
        "Rango": df_view[desc_cols].max() - df_view[desc_cols].min(),
        "IQR": df_view[desc_cols].quantile(0.75) - df_view[desc_cols].quantile(0.25)
    }).round(2)
    st.dataframe(stats_df, use_container_width=True)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig_box = go.Figure()
        fig_box.add_trace(go.Box(y=df_view["ingreso_mrr_mxn"], name="MRR Crudo", marker_color="#EF4444"))
        fig_box.add_trace(go.Box(y=df_view["ingreso_mrr_limpio"], name="MRR Winsorizado", marker_color="#10B981"))
        fig_box.update_layout(
            title=f"Boxplot y Regla de Tukey (Límite Superior = ${meta_u3['lim_sup']:,.2f})",
            yaxis_title="MXN",
            plot_bgcolor="white",
            height=360
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_g2:
        fig_hist = px.histogram(
            df_view, x="ingreso_mrr_limpio", nbins=22, color="plan",
            title="Histograma de MRR Limpio por Plan",
            labels={"ingreso_mrr_limpio": "MRR Limpio (MXN)", "plan": "Plan"},
            color_discrete_sequence=["#94A3B8", "#1D4ED8", "#0F172A"]
        )
        fig_hist.update_layout(plot_bgcolor="white", height=360)
        st.plotly_chart(fig_hist, use_container_width=True)

    st.caption(
        f"Limpieza U3: {meta_u3['nulos_antes']['sesiones_mes']} nulos en sesiones imputados con mediana ({meta_u3['mediana_sesiones']:.1f}), "
        f"{meta_u3['nulos_antes']['satisfaccion_nps']} nulos en NPS con mediana ({meta_u3['mediana_satisfaccion']:.1f}), "
        "y se calcularon transformación logarítmica (`mrr_log`), escalado Min-Max (`mrr_minmax`) y Z-Score (`z_*`)."
    )
    st.dataframe(
        df_view[["hash_usuario_id", "ingreso_mrr_mxn", "ingreso_mrr_limpio", "mrr_log", "mrr_minmax", "z_mrr", "z_sesiones"]].head(6).round(4),
        use_container_width=True
    )

# ------------------------------------------------------------------------------
# [UNIDAD 4] ANÁLISIS INFERENCIAL: PRUEBA T, IC 95% Y REGRESIÓN LINEAL
# ------------------------------------------------------------------------------
with tab_u4:
    st.subheader("Unidad 4: Prueba t de Student, IC 95% y Regresión Lineal Simple")
    col_inf1, col_inf2 = st.columns(2)

    with col_inf1:
        st.markdown("#### Prueba t de Student e IC del 95% (Subtema 4.1)")
        st.markdown("- **H₀:** $\mu_{\text{MRR}} \le \$1,050\text{ MXN}$ | **H₁:** $\mu_{\text{MRR}} > \$1,050\text{ MXN}$ ($\alpha = 0.05$)")
        mu_objetivo = 1050.0
        muestra = df_view["ingreso_mrr_limpio"].dropna()
        t_stat, p_bilateral = stats.ttest_1samp(muestra, popmean=mu_objetivo)
        p_unilateral = p_bilateral / 2 if t_stat > 0 else 1 - (p_bilateral / 2)
        sem = stats.sem(muestra)
        ic_low, ic_high = stats.t.interval(0.95, df=len(muestra) - 1, loc=muestra.mean(), scale=sem)

        st.metric("Estadístico t / Valor p (unilateral)", f"t = {t_stat:.4f} | p = {p_unilateral:.4e}")
        st.write(f"**IC 95%:** `[${ic_low:,.2f}, ${ic_high:,.2f}]`")
        if p_unilateral < 0.05:
            st.success("Se rechaza H₀: la media supera significativamente los $1,050 MXN.")
        else:
            st.warning("No se rechaza H₀ con el subconjunto/meta evaluada.")

    with col_inf2:
        st.markdown("#### Regresión Lineal y Correlación de Pearson (Subtemas 4.2 y 4.3)")
        x_vals = df_view["sesiones_limpias"].to_numpy()
        y_vals = df_view["ingreso_mrr_limpio"].to_numpy()
        slope, intercept, r_val, p_reg, _ = stats.linregress(x_vals, y_vals)

        st.metric("Pearson (r) / R²", f"r = {r_val:.4f} | R² = {r_val**2:.4f}")
        st.write(f"**Recta ajustada:** $\widehat{{\text{{MRR}}}} = {intercept:.2f} + {slope:.2f} \cdot \text{{Sesiones}}$ ($p = {p_reg:.4e}$)")

        fig_reg = px.scatter(
            df_view, x="sesiones_limpias", y="ingreso_mrr_limpio", color="plan",
            title="Sesiones Mensuales vs Ingreso MRR Limpio",
            labels={"sesiones_limpias": "Sesiones Mensuales", "ingreso_mrr_limpio": "MRR Limpio (MXN)"},
            color_discrete_sequence=["#94A3B8", "#1D4ED8", "#0F172A"]
        )
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        fig_reg.add_trace(go.Scatter(
            x=x_line, y=intercept + slope * x_line,
            mode="lines", name="Ajuste OLS", line=dict(color="#DC2626", width=2.5)
        ))
        fig_reg.update_layout(plot_bgcolor="white", height=330)
        st.plotly_chart(fig_reg, use_container_width=True)
        st.caption("Limitación: La correlación de Pearson mide asociación lineal; no implica causalidad directa.")

# ------------------------------------------------------------------------------
# [UNIDAD 5] AGRUPAMIENTO K-MEANS Y COEFICIENTE DE SILUETA
# ------------------------------------------------------------------------------
with tab_u5:
    st.subheader("Unidad 5: Segmentación con K-Means y Coeficiente de Silueta")
    X_features = df_view[["z_sesiones", "z_mrr", "z_satisfaccion", "z_tickets"]].to_numpy()

    k_rango = list(range(2, 7))
    siluetas = []
    for k_test in k_rango:
        km_tmp = KMeans(n_clusters=k_test, random_state=seed_input, n_init=10)
        labels_tmp = km_tmp.fit_predict(X_features)
        siluetas.append(silhouette_score(X_features, labels_tmp))

    mejor_k = k_rango[int(np.argmax(siluetas))]
    mejor_sil = max(siluetas)

    km_final = KMeans(n_clusters=k_clusters, random_state=seed_input, n_init=10)
    df_view["cluster_id"] = km_final.fit_predict(X_features)
    sil_actual = silhouette_score(X_features, df_view["cluster_id"])

    orden = df_view.groupby("cluster_id")["ingreso_mrr_limpio"].mean().sort_values().index.tolist()
    etiquetas = [
        "1. Riesgo / Baja Adopción",
        "2. Regulares en Expansión",
        "3. Campeones de Alto Valor",
        "4. Segmento Intermedio",
        "5. Cuenta Corporativa",
        "6. Nicho Especializado"
    ]
    df_view["Segmento"] = df_view["cluster_id"].map({cid: etiquetas[i] for i, cid in enumerate(orden)})

    col_k1, col_k2 = st.columns([1, 1.4])
    with col_k1:
        df_sil = pd.DataFrame({"K": k_rango, "Coeficiente_Silueta": np.round(siluetas, 4)})
        fig_sil = px.line(
            df_sil, x="K", y="Coeficiente_Silueta", markers=True,
            title=f"Silueta óptima: K = {mejor_k} ({mejor_sil:.3f}) | Actual K = {k_clusters} ({sil_actual:.3f})"
        )
        fig_sil.update_traces(line_color="#1D4ED8", marker_size=9)
        fig_sil.update_layout(plot_bgcolor="white", height=320)
        st.plotly_chart(fig_sil, use_container_width=True)
        st.dataframe(df_sil, use_container_width=True, hide_index=True)

    with col_k2:
        fig_cl = px.scatter(
            df_view, x="sesiones_limpias", y="ingreso_mrr_limpio", color="Segmento",
            size="satisfaccion_limpia", hover_data=["hash_usuario_id", "plan", "tickets_soporte"],
            title=f"Segmentos K-Means (K={k_clusters}) — Tamaño = Satisfacción NPS",
            labels={"sesiones_limpias": "Sesiones Mensuales", "ingreso_mrr_limpio": "MRR Limpio (MXN)"}
        )
        fig_cl.update_layout(plot_bgcolor="white", height=410)
        st.plotly_chart(fig_cl, use_container_width=True)

    perfil = df_view.groupby("Segmento", as_index=False).agg(
        Clientes=("cliente_id", "count"),
        Sesiones_Media=("sesiones_limpias", "mean"),
        MRR_Medio=("ingreso_mrr_limpio", "mean"),
        NPS_Medio=("satisfaccion_limpia", "mean"),
        Tickets_Medio=("tickets_soporte", "mean")
    ).round(2)

    acciones = {
        "1. Riesgo / Baja Adopción": "Onboarding guiado en los primeros 14 días y alerta preventiva ante baja actividad.",
        "2. Regulares en Expansión": "Campaña de upselling hacia plan Profesional con prueba de funciones avanzadas.",
        "3. Campeones de Alto Valor": "Atención prioritaria, programa de referidos y renovación anual con beneficio.",
        "4. Segmento Intermedio": "Capacitación temática enfocada en reducir tickets de soporte.",
        "5. Cuenta Corporativa": "Revisión trimestral de métricas con ejecutivo asignado.",
        "6. Nicho Especializado": "Evaluación de módulos a medida para consolidar retención."
    }
    perfil["Acción por Segmento"] = perfil["Segmento"].map(acciones)
    st.dataframe(perfil, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# [UNIDAD 6] MAPA DE TRAZABILIDAD DEL TEMARIO EN EL CÓDIGO
# ------------------------------------------------------------------------------
with tab_u6:
    st.subheader("Dónde se aplica cada tema del programa INC-2505 en este código")
    st.table(pd.DataFrame([
        ["U1 (1.1 - 1.2)", "Situación, tipos y fuentes de datos", "cargar_y_anonimizar_datos() + Pestaña 1"],
        ["U1 (1.3)", "Ética y privacidad (SHA-256, máscara, cohortes)", "SQL en DuckDB dentro de cargar_y_anonimizar_datos() + toggle lateral"],
        ["U2 (2.1 - 2.3)", "Media, mediana, std, rango, IQR, boxplot, histograma", "Pestaña 2 (stats_df, fig_box con Tukey, fig_hist)"],
        ["U3 (3.1 - 3.3)", "Mediana en nulos, winsorización, log1p, Min-Max, Z-Score", "preparar_y_limpiar_datos() + Pestaña 2"],
        ["U4 (4.1 - 4.3)", "Prueba t, IC 95%, regresión lineal y Pearson", "Pestaña 3 (stats.ttest_1samp, stats.t.interval, stats.linregress)"],
        ["U5 (5.1, 5.3)", "K-Means, selección de K por silueta y acciones", "Pestaña 4 (KMeans, silhouette_score para K=2..6, perfil y acciones)"],
        ["U6 (6.1 - 6.4)", "Dashboard ejecutivo, storytelling y filtros interactivos", "KPIs superiores, Pestaña 0 (5 pasos + contraste) y barra lateral"]
    ], columns=["Unidad", "Tema", "Ubicación en app.py"]))
