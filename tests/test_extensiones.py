"""Pruebas para CVaR, optimización de Markowitz, backtesting, FRED y Power BI.

Todas usan datos sintéticos y no requieren conexión a internet (la descarga
de FRED se sustituye por un descargador falso).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RUTA_PROYECTO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUTA_PROYECTO))

from src.backtesting import (  # noqa: E402
    backtest_cruce_medias,
    backtest_rebalanceo,
    comparar_estrategias,
    senal_cruce_medias,
)
from src.data_loader import filtrar_dias_habiles  # noqa: E402
from src.export_powerbi import exportar_modelo_powerbi  # noqa: E402
from src.macro_data import (  # noqa: E402
    calcular_inflacion_interanual,
    deflactar_retorno_anual,
    descargar_series_fred,
    leer_csv_fred,
    tasa_libre_riesgo_diaria,
    tasa_libre_riesgo_media,
)
from src.metrics import calcular_cvar, calcular_retornos, calcular_var, resumen_metricas  # noqa: E402
from src.portfolio import (  # noqa: E402
    calcular_frontera_eficiente,
    estadisticas_anuales,
    optimizar_max_sharpe,
    optimizar_min_volatilidad,
    rendimiento_portafolio,
    simular_portafolios,
)


@pytest.fixture
def precios_sinteticos() -> pd.DataFrame:
    """Tres activos con perfiles distintos sobre 600 días hábiles."""
    rng = np.random.default_rng(0)
    fechas = pd.bdate_range("2021-01-01", periods=600)
    medias = np.array([0.0008, 0.0003, 0.0001])
    vols = np.array([0.02, 0.01, 0.004])
    retornos = rng.normal(medias, vols, size=(600, 3))
    precios = 100 * np.cumprod(1 + retornos, axis=0)
    return pd.DataFrame(precios, index=fechas, columns=["ACC", "BONO", "CASH"])


@pytest.fixture
def retornos_sinteticos(precios_sinteticos: pd.DataFrame) -> pd.DataFrame:
    return calcular_retornos(precios_sinteticos)


# ---------------------------------------------------------------------------
# CVaR
# ---------------------------------------------------------------------------


def test_cvar_mayor_o_igual_que_var(retornos_sinteticos: pd.DataFrame) -> None:
    cvar = calcular_cvar(retornos_sinteticos)
    var = calcular_var(retornos_sinteticos)
    assert (cvar >= var - 1e-12).all()
    assert (cvar > 0).all()


def test_cvar_valor_exacto() -> None:
    # 20 retornos: al 90% la cola son los 2 peores (-0.10 y -0.05) → CVaR 0.075.
    r = pd.Series([-0.10, -0.05] + [0.01] * 18, name="X")
    assert calcular_cvar(r, confianza=0.90)["X"] == pytest.approx(0.075, rel=0.05)


def test_cvar_confianza_invalida(retornos_sinteticos: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        calcular_cvar(retornos_sinteticos, confianza=1.5)


def test_resumen_incluye_cvar(retornos_sinteticos: pd.DataFrame) -> None:
    assert "cvar_95" in resumen_metricas(retornos_sinteticos).columns


# ---------------------------------------------------------------------------
# Markowitz
# ---------------------------------------------------------------------------


def test_pesos_optimos_validos(retornos_sinteticos: pd.DataFrame) -> None:
    for pesos in (
        optimizar_max_sharpe(retornos_sinteticos, tasa_libre_riesgo=0.0),
        optimizar_min_volatilidad(retornos_sinteticos),
    ):
        assert pesos.sum() == pytest.approx(1.0)
        assert (pesos >= -1e-9).all()


def test_max_sharpe_supera_simulaciones(retornos_sinteticos: pd.DataFrame) -> None:
    mu, cov = estadisticas_anuales(retornos_sinteticos)
    pesos = optimizar_max_sharpe(retornos_sinteticos, tasa_libre_riesgo=0.0)
    sharpe_opt = rendimiento_portafolio(pesos.values, mu, cov, 0.0)[2]
    simulados = simular_portafolios(retornos_sinteticos, 2000, tasa_libre_riesgo=0.0)
    assert sharpe_opt >= simulados["sharpe"].max() - 1e-6


def test_min_vol_es_la_menor(retornos_sinteticos: pd.DataFrame) -> None:
    mu, cov = estadisticas_anuales(retornos_sinteticos)
    pesos = optimizar_min_volatilidad(retornos_sinteticos)
    vol_opt = rendimiento_portafolio(pesos.values, mu, cov)[1]
    simulados = simular_portafolios(retornos_sinteticos, 2000)
    assert vol_opt <= simulados["volatilidad"].min() + 1e-9


def test_peso_maximo_respetado(retornos_sinteticos: pd.DataFrame) -> None:
    pesos = optimizar_max_sharpe(retornos_sinteticos, peso_max=0.4)
    assert (pesos <= 0.4 + 1e-6).all()


def test_peso_maximo_inviable(retornos_sinteticos: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        optimizar_max_sharpe(retornos_sinteticos, peso_max=0.2)


def test_frontera_monotona(retornos_sinteticos: pd.DataFrame) -> None:
    frontera = calcular_frontera_eficiente(retornos_sinteticos, n_puntos=15)
    assert len(frontera) >= 10
    # En la rama eficiente, más retorno exige más (o igual) volatilidad.
    assert frontera["volatilidad"].diff().dropna().min() >= -1e-6


def test_un_solo_activo(retornos_sinteticos: pd.DataFrame) -> None:
    pesos = optimizar_max_sharpe(retornos_sinteticos[["ACC"]])
    assert pesos.tolist() == [1.0]


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------


def test_senal_sin_look_ahead(precios_sinteticos: pd.DataFrame) -> None:
    resultado = backtest_cruce_medias(precios_sinteticos["ACC"], 20, 60, 0.0)
    senal = senal_cruce_medias(precios_sinteticos["ACC"], 20, 60)
    # La posición de hoy es la señal de ayer.
    pd.testing.assert_series_equal(
        resultado["posicion"].iloc[1:], senal.shift(1).iloc[1:].astype(float), check_names=False
    )


def test_senal_siempre_dentro_equivale_buy_hold(precios_sinteticos: pd.DataFrame) -> None:
    from src.backtesting import backtest_senal

    serie = precios_sinteticos["ACC"]
    resultado = backtest_senal(serie, pd.Series(1, index=serie.index), costo_transaccion=0.0)
    # Solo se pierde el primer día (la posición entra en t+1, el retorno de t0 es 0).
    assert resultado["valor_estrategia"].iloc[-1] == pytest.approx(
        resultado["valor_buy_hold"].iloc[-1]
    )


def test_ventanas_invalidas(precios_sinteticos: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        senal_cruce_medias(precios_sinteticos["ACC"], 200, 50)


def test_rebalanceo_nunca_es_buy_hold(precios_sinteticos: pd.DataFrame) -> None:
    pesos = pd.Series({"ACC": 0.5, "BONO": 0.3, "CASH": 0.2})
    resultado = backtest_rebalanceo(precios_sinteticos, pesos, "nunca", 0.0)
    esperado = (precios_sinteticos.iloc[-1] / precios_sinteticos.iloc[0] * pesos).sum()
    assert resultado["valor"].iloc[-1] == pytest.approx(esperado)
    assert not resultado["rebalanceo"].any()


def test_rebalanceo_mensual_cuenta_eventos(precios_sinteticos: pd.DataFrame) -> None:
    pesos = pd.Series({"ACC": 0.5, "BONO": 0.3, "CASH": 0.2})
    resultado = backtest_rebalanceo(precios_sinteticos, pesos, "mensual", 0.001)
    meses = pd.DatetimeIndex(precios_sinteticos.index).to_period("M").nunique()
    assert resultado["rebalanceo"].sum() == meses
    assert (resultado["rotacion"] >= 0).all()


def test_costos_reducen_valor(precios_sinteticos: pd.DataFrame) -> None:
    pesos = pd.Series({"ACC": 0.5, "BONO": 0.3, "CASH": 0.2})
    sin = backtest_rebalanceo(precios_sinteticos, pesos, "mensual", 0.0)["valor"].iloc[-1]
    con = backtest_rebalanceo(precios_sinteticos, pesos, "mensual", 0.01)["valor"].iloc[-1]
    assert con < sin


def test_comparar_estrategias(precios_sinteticos: pd.DataFrame) -> None:
    bt = backtest_cruce_medias(precios_sinteticos["ACC"], 20, 60)
    tabla = comparar_estrategias(
        {"SMA": bt["retorno_estrategia"], "B&H": bt["retorno_activo"]}
    )
    assert list(tabla.index) == ["SMA", "B&H"]
    assert "sharpe" in tabla.columns


# ---------------------------------------------------------------------------
# FRED (sin red)
# ---------------------------------------------------------------------------

CSV_TASA = "observation_date,DGS3MO\n2024-01-01,\n2024-01-02,5.00\n2024-01-03,4.00\n"
CSV_IPC = "observation_date,CPIAUCSL\n" + "\n".join(
    f"2023-{m:02d}-01,{100 + m}" for m in range(1, 13)
) + "\n2024-01-01,104.0\n"


def test_leer_csv_fred_maneja_faltantes() -> None:
    df = leer_csv_fred("DATE,DGS10\n2024-01-01,.\n2024-01-02,4.1\n")
    assert np.isnan(df["DGS10"].iloc[0])
    assert df["DGS10"].iloc[1] == pytest.approx(4.1)


def test_descargar_series_fred_con_descargador_falso() -> None:
    def falso(url: str) -> str:
        return CSV_TASA if "DGS3MO" in url else CSV_IPC

    macro = descargar_series_fred(
        ["DGS3MO", "CPIAUCSL"], inicio="2023-01-01", guardar=False, descargador=falso
    )
    assert list(macro.columns) == ["DGS3MO", "CPIAUCSL"]
    assert tasa_libre_riesgo_media(macro) == pytest.approx(0.045)
    inflacion = calcular_inflacion_interanual(macro)
    assert inflacion.iloc[-1] == pytest.approx(104 / 101 - 1)


def test_tasa_diaria_alineada() -> None:
    macro = leer_csv_fred(CSV_TASA)
    indice = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    rf = tasa_libre_riesgo_diaria(macro, indice)
    assert rf.index.equals(indice)
    assert rf.iloc[-1] == pytest.approx(1.04 ** (1 / 252) - 1)  # forward fill del 4%


def test_fisher() -> None:
    real = deflactar_retorno_anual(pd.Series([0.10]), 0.05)
    assert real.iloc[0] == pytest.approx(1.10 / 1.05 - 1)


# ---------------------------------------------------------------------------
# Utilidades y Power BI
# ---------------------------------------------------------------------------


def test_filtrar_dias_habiles() -> None:
    df = pd.DataFrame({"x": range(7)}, index=pd.date_range("2024-01-01", periods=7))
    assert len(filtrar_dias_habiles(df)) == 5


def test_exportar_powerbi(precios_sinteticos: pd.DataFrame, tmp_path: Path) -> None:
    pesos = pd.DataFrame({"max_sharpe": [0.6, 0.4, 0.0]}, index=precios_sinteticos.columns)
    rutas = exportar_modelo_powerbi(precios_sinteticos, pesos=pesos, carpeta=tmp_path)
    assert {"dim_activo", "dim_fecha", "fact_precios", "fact_metricas", "fact_pesos"} <= set(rutas)
    hechos = pd.read_csv(rutas["fact_precios"])
    assert len(hechos) == precios_sinteticos.size
    assert {"fecha", "ticker", "precio", "retorno", "drawdown"} <= set(hechos.columns)


def test_exportar_powerbi_pesos_historicos(precios_sinteticos: pd.DataFrame, tmp_path: Path) -> None:
    historial = pd.DataFrame(
        [[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]],
        index=pd.to_datetime(["2022-03-31", "2022-06-30"]),
        columns=precios_sinteticos.columns,
    )
    rutas = exportar_modelo_powerbi(precios_sinteticos, pesos_historicos={"paridad": historial}, carpeta=tmp_path)
    tabla = pd.read_csv(rutas["fact_pesos_historicos"])
    assert list(tabla.columns) == ["estrategia", "fecha", "ticker", "peso"]
    assert len(tabla) == 6
