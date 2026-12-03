"""Dashboard interactivo del Proyecto 1 — Análisis de Activos Financieros.

Ejecutar desde la raíz del proyecto:

    streamlit run app/dashboard.py

Pestañas: resumen de métricas (con CVaR), precios y retornos, riesgo,
frontera eficiente de Markowitz, backtesting (incluye validación
walk-forward) y contexto macro (FRED).
Toda la lógica vive en ``src/``; este archivo solo orquesta la interfaz.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import List, Optional

import pandas as pd
import streamlit as st

RUTA_PROYECTO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUTA_PROYECTO))

from src.backtesting import (  # noqa: E402
    backtest_cruce_medias,
    backtest_rebalanceo,
    backtest_walk_forward,
    bootstrap_diferencia_sharpe,
    comparar_estrategias,
    rotacion_anual,
)
from src.data_loader import (  # noqa: E402
    ACTIVOS_INFO,
    TICKERS_DEFAULT,
    descargar_precios,
    filtrar_dias_habiles,
)
from src.macro_data import (  # noqa: E402
    SERIES_FRED_DEFAULT,
    calcular_inflacion_interanual,
    descargar_series_fred,
    tasa_libre_riesgo_diaria,
    tasa_libre_riesgo_media,
)
from src.metrics import (  # noqa: E402
    calcular_drawdown,
    calcular_retorno_acumulado,
    calcular_retornos,
    calcular_volatilidad,
    resumen_metricas,
)
from src.portfolio import (  # noqa: E402
    calcular_frontera_eficiente,
    crear_estimador_pesos,
    estadisticas_anuales,
    optimizar_max_sharpe,
    optimizar_min_volatilidad,
    rendimiento_portafolio,
    simular_portafolios,
)
from src.visualizer import (  # noqa: E402
    graficar_backtest,
    graficar_frontera_eficiente,
    graficar_pesos,
    graficar_pesos_historicos,
    graficar_retorno_interactivo,
    graficar_series_macro,
    graficar_volatilidad_interactiva,
)

st.set_page_config(page_title="Análisis de Activos Financieros", layout="wide")

FORMATO_METRICAS = {
    "retorno_total": "{:.1%}",
    "retorno_anualizado": "{:.1%}",
    "volatilidad_anualizada": "{:.1%}",
    "max_drawdown": "{:.1%}",
    "sharpe": "{:.2f}",
    "var_95": "{:.2%}",
    "cvar_95": "{:.2%}",
}


# ---------------------------------------------------------------------------
# Carga de datos con caché (evita volver a descargar en cada interacción)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=6 * 3600, show_spinner="Descargando precios de Yahoo Finance…")
def cargar_precios(tickers: tuple, inicio: str, fin: str) -> pd.DataFrame:
    precios = descargar_precios(list(tickers), inicio=inicio, fin=fin, guardar=False)
    return filtrar_dias_habiles(precios).dropna()


@st.cache_data(ttl=24 * 3600, show_spinner="Descargando series de FRED…")
def cargar_macro(inicio: str, fin: str) -> pd.DataFrame:
    return descargar_series_fred(inicio=inicio, fin=fin, guardar=False)


ESTRATEGIAS_WF = {
    "Pesos iguales": "pesos_iguales",
    "Paridad de riesgo": "paridad_riesgo",
    "Mínima volatilidad": "min_volatilidad",
    "Máximo Sharpe": "max_sharpe",
}


@st.cache_data(show_spinner="Ejecutando walk-forward…")
def correr_walk_forward(
    precios: pd.DataFrame,
    estrategia: str,
    tbill: Optional[pd.Series],
    rf_fija: float,
    peso_max: float,
    cov_estimador: str,
    contraccion_mu: float,
    ventana: Optional[int],
    frecuencia: str,
    costo: float,
):
    estimador = crear_estimador_pesos(
        estrategia, tbill if tbill is not None else rf_fija, peso_max, cov_estimador, contraccion_mu
    )
    return backtest_walk_forward(precios, estimador, ventana, frecuencia, costo)


def etiqueta(ticker: str) -> str:
    info = ACTIVOS_INFO.get(ticker)
    return f"{ticker} — {info['nombre']}" if info else ticker


# ---------------------------------------------------------------------------
# Barra lateral: parámetros del análisis
# ---------------------------------------------------------------------------

st.sidebar.header("Parámetros")
tickers: List[str] = st.sidebar.multiselect(
    "Activos", TICKERS_DEFAULT, default=TICKERS_DEFAULT, format_func=etiqueta
)
inicio = st.sidebar.date_input("Desde", date(2015, 1, 1))
fin = st.sidebar.date_input("Hasta", date.today())
usar_fred = st.sidebar.checkbox("Tasa libre de riesgo desde FRED (T-Bill 3M)", value=True)
rf_manual = st.sidebar.number_input("Tasa libre de riesgo manual (%)", 0.0, 20.0, 5.0, 0.25)

if len(tickers) < 2:
    st.warning("Selecciona al menos dos activos.")
    st.stop()

try:
    precios = cargar_precios(tuple(tickers), str(inicio), str(fin))
except Exception as error:  # noqa: BLE001 — se muestra al usuario
    st.error(f"No se pudieron descargar los precios: {error}")
    st.stop()

if len(precios) < 60:
    st.error("Muy pocas fechas con datos completos para los activos elegidos.")
    st.stop()

macro: Optional[pd.DataFrame] = None
rf = rf_manual / 100
if usar_fred:
    try:
        macro = cargar_macro(str(inicio), str(fin))
        rf = tasa_libre_riesgo_media(macro, "DGS3MO")
    except Exception as error:  # noqa: BLE001
        st.sidebar.warning(f"FRED no disponible ({error}); se usa la tasa manual.")
st.sidebar.metric("Tasa libre de riesgo usada", f"{rf:.2%}")

retornos = calcular_retornos(precios)

st.title("Análisis de Activos Financieros")
st.caption(
    f"{len(tickers)} activos · {precios.index.min():%Y-%m-%d} → {precios.index.max():%Y-%m-%d} "
    f"· {len(precios)} días hábiles con datos completos"
)

tab_resumen, tab_precios, tab_riesgo, tab_markowitz, tab_backtest, tab_macro = st.tabs(
    ["Resumen", "Precios y retornos", "Riesgo", "Markowitz", "Backtesting", "Macro (FRED)"]
)

# ---------------------------------------------------------------------------
with tab_resumen:
    resumen = resumen_metricas(retornos, rf)
    mejor = resumen["sharpe"].idxmax()
    peor_dd = resumen["max_drawdown"].idxmin()
    c1, c2, c3 = st.columns(3)
    c1.metric("Mejor Sharpe", mejor, f"{resumen.loc[mejor, 'sharpe']:.2f}")
    c2.metric(
        "Mayor retorno anualizado",
        resumen["retorno_anualizado"].idxmax(),
        f"{resumen['retorno_anualizado'].max():.1%}",
    )
    c3.metric(
        "Peor drawdown", peor_dd, f"{resumen.loc[peor_dd, 'max_drawdown']:.1%}", delta_color="inverse"
    )
    st.dataframe(resumen.style.format(FORMATO_METRICAS), width="stretch")
    st.caption(
        "VaR/CVaR: pérdida diaria histórica al 95%. CVaR = pérdida media de los días "
        "peores que el VaR (Expected Shortfall)."
    )

# ---------------------------------------------------------------------------
with tab_precios:
    st.plotly_chart(
        graficar_retorno_interactivo(calcular_retorno_acumulado(retornos)), width="stretch"
    )
    st.subheader("Correlación de retornos diarios")
    st.dataframe(
        retornos.corr().style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1).format("{:.2f}"),
        width="stretch",
    )

# ---------------------------------------------------------------------------
with tab_riesgo:
    ventana = st.slider("Ventana de volatilidad (días)", 10, 126, 21)
    st.plotly_chart(
        graficar_volatilidad_interactiva(calcular_volatilidad(retornos, ventana)),
        width="stretch",
    )
    st.plotly_chart(
        graficar_backtest(
            calcular_drawdown(retornos) * 100,
            titulo="Drawdown (%)",
        ).update_yaxes(title="Drawdown (%)"),
        width="stretch",
    )

# ---------------------------------------------------------------------------
with tab_markowitz:
    col_a, col_b = st.columns(2)
    peso_max = col_a.slider("Peso máximo por activo", 1 / len(tickers), 1.0, 1.0, 0.05)
    n_sim = col_b.select_slider("Portafolios simulados", [1000, 3000, 5000, 10000], 5000)
    try:
        mu, cov = estadisticas_anuales(retornos)
        p_sharpe = optimizar_max_sharpe(retornos, rf, peso_max)
        p_minvol = optimizar_min_volatilidad(retornos, peso_max)
        frontera = calcular_frontera_eficiente(retornos, 40, peso_max)
        simulados = simular_portafolios(retornos, n_sim, rf)
    except (ValueError, RuntimeError) as error:
        st.error(f"No se pudo optimizar: {error}")
    else:
        r_s, v_s, s_s = rendimiento_portafolio(p_sharpe.values, mu, cov, rf)
        r_m, v_m, s_m = rendimiento_portafolio(p_minvol.values, mu, cov, rf)
        activos = pd.DataFrame({"retorno": mu, "volatilidad": cov.values.diagonal() ** 0.5})
        st.plotly_chart(
            graficar_frontera_eficiente(
                simulados,
                frontera,
                {"Máximo Sharpe": (v_s, r_s), "Mínima volatilidad": (v_m, r_m)},
                activos,
            ),
            width="stretch",
        )
        c1, c2 = st.columns(2)
        c1.metric("Máx. Sharpe — retorno / vol", f"{r_s:.1%} / {v_s:.1%}", f"Sharpe {s_s:.2f}")
        c2.metric("Mín. volatilidad — retorno / vol", f"{r_m:.1%} / {v_m:.1%}", f"Sharpe {s_m:.2f}")
        pesos = pd.DataFrame({"Máximo Sharpe": p_sharpe, "Mínima volatilidad": p_minvol})
        st.plotly_chart(graficar_pesos(pesos), width="stretch")
        st.caption(
            "Estimaciones in-sample: μ y Σ históricos. Los pesos óptimos son sensibles "
            "al periodo; valídalos fuera de muestra en la pestaña de backtesting."
        )
        st.session_state["pesos_markowitz"] = pesos

# ---------------------------------------------------------------------------
with tab_backtest:
    st.subheader("Cruce de medias móviles")
    c1, c2, c3, c4 = st.columns(4)
    activo = c1.selectbox("Activo", tickers, format_func=etiqueta)
    corta = c2.number_input("Media corta", 5, 200, 50)
    larga = c3.number_input("Media larga", 20, 400, 200)
    costo_pb = c4.number_input("Costo por operación (pb)", 0, 100, 10)
    if corta >= larga:
        st.error("La media corta debe ser menor que la larga.")
    else:
        # Fuera del mercado, la liquidez rinde el T-Bill vigente (si FRED está disponible).
        rf_diaria = tasa_libre_riesgo_diaria(macro, precios.index) if macro is not None else None
        bt = backtest_cruce_medias(precios[activo], corta, larga, costo_pb / 10_000, rf_diaria)
        st.plotly_chart(
            graficar_backtest(
                bt[["valor_estrategia", "valor_buy_hold"]].rename(
                    columns={"valor_estrategia": f"SMA {corta}/{larga}", "valor_buy_hold": "Buy & hold"}
                )
            ),
            width="stretch",
        )
        tabla = comparar_estrategias(
            {f"SMA {corta}/{larga}": bt["retorno_estrategia"], "Buy & hold": bt["retorno_activo"]}, rf
        )
        st.dataframe(tabla.style.format(FORMATO_METRICAS), width="stretch")
        st.caption(f"Días invertido: {bt['posicion'].mean():.0%} · operaciones: {int(bt['posicion'].diff().abs().sum())}")

    st.subheader("Rebalanceo periódico de portafolio")
    opciones = {"Pesos iguales": pd.Series(1 / len(tickers), index=tickers)}
    if "pesos_markowitz" in st.session_state:
        for nombre, serie in st.session_state["pesos_markowitz"].items():
            opciones[nombre] = serie
    eleccion = st.selectbox("Pesos objetivo", list(opciones))
    curvas = {}
    for frecuencia in ["nunca", "anual", "trimestral", "mensual"]:
        resultado = backtest_rebalanceo(precios, opciones[eleccion], frecuencia, costo_pb / 10_000)
        curvas[f"Rebalanceo {frecuencia}"] = resultado
    st.plotly_chart(
        graficar_backtest(pd.DataFrame({k: v["valor"] for k, v in curvas.items()})),
        width="stretch",
    )
    st.dataframe(
        comparar_estrategias({k: v["retorno"] for k, v in curvas.items()}, rf).style.format(
            FORMATO_METRICAS
        ),
        width="stretch",
    )
    if eleccion != "Pesos iguales":
        st.warning(
            "Los pesos de Markowitz se estimaron con todo el periodo: este backtest tiene "
            "sesgo de anticipación (in-sample). Usa la validación walk-forward de abajo."
        )

    st.subheader("Validación walk-forward (fuera de muestra)")
    st.caption(
        "En cada rebalanceo los pesos se reestiman solo con la ventana de datos anterior "
        "a esa fecha; la cartera opera al día siguiente y paga el costo sobre lo rotado."
    )
    w1, w2, w3 = st.columns(3)
    elegidas = w1.multiselect(
        "Estrategias", list(ESTRATEGIAS_WF), default=["Pesos iguales", "Paridad de riesgo", "Máximo Sharpe"]
    )
    etiqueta_ventana = w2.selectbox("Ventana de estimación", ["1 año", "2 años", "3 años", "Expansiva"], index=1)
    frecuencia_wf = w3.selectbox("Rebalanceo", ["mensual", "trimestral", "anual"], index=1)
    w4, w5, w6, w7 = st.columns(4)
    tope_wf = w4.slider("Tope por activo", 0.1, 1.0, 0.25, 0.05)
    contraccion = w5.slider("Contracción de μ hacia la media", 0.0, 1.0, 0.5, 0.1)
    usar_lw = w6.checkbox("Covarianza Ledoit-Wolf", value=True)
    sin_divisas = w7.checkbox("Excluir divisas (sin carry)", value=True)

    ventana_wf = {"1 año": 252, "2 años": 504, "3 años": 756, "Expansiva": None}[etiqueta_ventana]
    universo = precios.drop(columns=[c for c in precios.columns if c.endswith("=X")]) if sin_divisas else precios
    tbill = (macro["DGS3MO"] / 100).dropna() if macro is not None else None
    tope_efectivo = max(tope_wf, 1 / universo.shape[1])
    if tope_efectivo > tope_wf:
        st.info(f"Con {universo.shape[1]} activos el tope mínimo factible es {tope_efectivo:.0%}.")

    if universo.shape[1] < 2 or not elegidas:
        st.info("Elige al menos una estrategia y dos activos invertibles.")
    else:
        resultados_wf, historiales_wf = {}, {}
        try:
            for nombre in elegidas:
                resultados_wf[nombre], historiales_wf[nombre] = correr_walk_forward(
                    universo, ESTRATEGIAS_WF[nombre], tbill, rf, tope_efectivo,
                    "ledoit_wolf" if usar_lw else "muestral", contraccion,
                    ventana_wf, frecuencia_wf, costo_pb / 10_000,
                )
        except ValueError as error:
            st.error(f"No se pudo ejecutar el walk-forward: {error}")
        else:
            inicio_wf = max(r.index[0] for r in resultados_wf.values())
            rf_wf = float(tbill.loc[inicio_wf:].mean()) if tbill is not None else rf
            if "SPY" in universo.columns:
                resultados_wf["SPY buy & hold"] = backtest_rebalanceo(
                    universo.loc[inicio_wf:, ["SPY"]], pd.Series({"SPY": 1.0}), "nunca", 0.0
                )
            retornos_wf = {k: v["retorno"].loc[inicio_wf:] for k, v in resultados_wf.items()}
            st.plotly_chart(
                graficar_backtest(
                    pd.DataFrame({k: (1 + r).cumprod() for k, r in retornos_wf.items()}),
                    titulo="Walk-forward: valor de 1 unidad (fuera de muestra)",
                ),
                width="stretch",
            )
            tabla_wf = comparar_estrategias(retornos_wf, rf_wf)
            tabla_wf["rotacion_anual"] = [rotacion_anual(v.loc[inicio_wf:]) for v in resultados_wf.values()]
            st.dataframe(
                tabla_wf.style.format({**FORMATO_METRICAS, "rotacion_anual": "{:.2f}"}), width="stretch"
            )
            st.caption(f"Periodo fuera de muestra: {inicio_wf:%Y-%m-%d} → {universo.index.max():%Y-%m-%d}")

            ver = st.selectbox("Ver evolución de pesos de", list(historiales_wf))
            st.plotly_chart(graficar_pesos_historicos(historiales_wf[ver]), width="stretch")

            if len(retornos_wf) >= 2:
                st.markdown("**¿La diferencia de Sharpe es significativa?** (bootstrap por bloques de 21 días)")
                b1, b2 = st.columns(2)
                a = b1.selectbox("Estrategia A", list(retornos_wf), index=0)
                b = b2.selectbox("Estrategia B", list(retornos_wf), index=len(retornos_wf) - 1)
                if a != b:
                    prueba = bootstrap_diferencia_sharpe(
                        retornos_wf[a], retornos_wf[b], 1000, rf_diaria=(1 + rf_wf) ** (1 / 252) - 1
                    )
                    veredicto = "significativa" if prueba["p_valor"] < 0.05 else "no significativa"
                    st.write(
                        f"Diferencia de Sharpe {prueba['diferencia']:+.2f} · IC 95% "
                        f"[{prueba['ic_inferior']:+.2f}, {prueba['ic_superior']:+.2f}] · "
                        f"p = {prueba['p_valor']:.3f} → **{veredicto}** al 5%."
                    )

# ---------------------------------------------------------------------------
with tab_macro:
    if macro is None:
        st.info("Activa la opción de FRED en la barra lateral para ver el contexto macro.")
    else:
        st.plotly_chart(graficar_series_macro(macro), width="stretch")
        inflacion = calcular_inflacion_interanual(macro)
        if not inflacion.empty:
            st.metric(
                "Inflación EE.UU. interanual (último dato)",
                f"{inflacion.iloc[-1]:.2%}",
                help=f"Dato de {inflacion.index[-1]:%Y-%m}",
            )
        st.caption(" · ".join(f"{k}: {v}" for k, v in SERIES_FRED_DEFAULT.items()))
