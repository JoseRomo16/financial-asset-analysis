"""Pruebas de estimadores robustos y del backtest walk-forward.

Verifican en especial la ausencia de *look-ahead bias*: alterar los precios
posteriores a una fecha no debe cambiar ningún resultado anterior a ella.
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
    backtest_rebalanceo,
    backtest_senal,
    backtest_walk_forward,
    rotacion_anual,
)
from src.metrics import calcular_retornos  # noqa: E402
from src.portfolio import (  # noqa: E402
    contribucion_riesgo,
    covarianza_ledoit_wolf,
    crear_estimador_pesos,
    estadisticas_anuales,
    optimizar_max_sharpe,
    optimizar_paridad_riesgo,
)


@pytest.fixture
def precios() -> pd.DataFrame:
    """Cuatro activos correlacionados, 900 días hábiles."""
    rng = np.random.default_rng(7)
    fechas = pd.bdate_range("2019-01-01", periods=900)
    factor = rng.normal(0.0004, 0.01, size=(900, 1))
    ruido = rng.normal(0, [0.015, 0.01, 0.006, 0.02], size=(900, 4))
    retornos = factor * np.array([1.2, 0.8, 0.2, 1.5]) + ruido + np.array([0.0003, 0.0002, 0.0001, 0.0006])
    return pd.DataFrame(100 * np.cumprod(1 + retornos, axis=0), index=fechas, columns=list("ABCD"))


# ---------------------------------------------------------------------------
# Estimadores robustos
# ---------------------------------------------------------------------------


def test_ledoit_wolf_conserva_varianzas_y_es_definida_positiva(precios: pd.DataFrame) -> None:
    retornos = calcular_retornos(precios)
    cov, intensidad = covarianza_ledoit_wolf(retornos)
    assert 0.0 <= intensidad <= 1.0
    np.testing.assert_allclose(np.diag(cov), retornos.var().values, rtol=1e-10)
    assert np.linalg.eigvalsh(cov.values).min() > 0


def test_ledoit_wolf_contrae_mas_con_pocos_datos(precios: pd.DataFrame) -> None:
    retornos = calcular_retornos(precios)
    _, intensidad_corta = covarianza_ledoit_wolf(retornos.iloc[:30])
    _, intensidad_larga = covarianza_ledoit_wolf(retornos)
    assert intensidad_corta > intensidad_larga


def test_contraccion_mu_total_iguala_retornos(precios: pd.DataFrame) -> None:
    mu, _ = estadisticas_anuales(calcular_retornos(precios), contraccion_mu=1.0)
    assert mu.std() == pytest.approx(0.0, abs=1e-12)


def test_paridad_riesgo_iguala_contribuciones(precios: pd.DataFrame) -> None:
    retornos = calcular_retornos(precios)
    pesos = optimizar_paridad_riesgo(retornos)
    _, cov = estadisticas_anuales(retornos)
    contribuciones = contribucion_riesgo(pesos, cov)
    assert pesos.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(contribuciones.values, 0.25, atol=1e-4)


def test_paridad_riesgo_diagonal_es_inverso_volatilidad() -> None:
    rng = np.random.default_rng(1)
    retornos = pd.DataFrame(rng.normal(0, [0.01, 0.02, 0.04], size=(5000, 3)), columns=list("XYZ"))
    pesos = optimizar_paridad_riesgo(retornos)
    inverso = 1 / retornos.std()
    np.testing.assert_allclose(pesos.values, (inverso / inverso.sum()).values, atol=0.01)


def test_estimador_usa_tasa_vigente_sin_mirar_el_futuro(precios: pd.DataFrame) -> None:
    retornos = calcular_retornos(precios).iloc[:300]
    corte = retornos.index[-1]
    # La tasa salta a 50% justo después del final de la ventana.
    tasas = pd.Series(0.02, index=precios.index)
    tasas.loc[tasas.index > corte] = 0.50
    estimador = crear_estimador_pesos("max_sharpe", tasas, cov_estimador="muestral", contraccion_mu=0.0)
    esperado = optimizar_max_sharpe(retornos, 0.02)
    pd.testing.assert_series_equal(estimador(retornos), esperado, check_names=False, atol=1e-6)


def test_estrategia_invalida() -> None:
    with pytest.raises(ValueError):
        crear_estimador_pesos("adivinar")


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------


def test_walk_forward_ventanas_terminan_en_la_fecha_de_rebalanceo(precios: pd.DataFrame) -> None:
    ultimas_fechas = []

    def espia(muestra: pd.DataFrame) -> pd.Series:
        ultimas_fechas.append(muestra.index[-1])
        assert len(muestra) <= 126
        return pd.Series(1 / muestra.shape[1], index=muestra.columns)

    resultado, historial = backtest_walk_forward(
        precios, espia, ventana=126, frecuencia="mensual", ventana_minima=126
    )
    assert list(historial.index) == ultimas_fechas
    rebalanceos = [resultado.index[0], *resultado.index[resultado["rebalanceo"]]]
    assert ultimas_fechas == rebalanceos


def test_walk_forward_sin_look_ahead(precios: pd.DataFrame) -> None:
    estimador = crear_estimador_pesos("max_sharpe", 0.02, peso_max=0.6)
    base, pesos_base = backtest_walk_forward(precios, estimador, ventana=252, frecuencia="trimestral")

    # Se altera drásticamente el futuro a partir de la mitad de la muestra.
    corte = precios.index[600]
    alterado = precios.copy()
    alterado.loc[alterado.index > corte, "D"] *= np.linspace(1, 5, (alterado.index > corte).sum())
    nuevo, pesos_nuevo = backtest_walk_forward(alterado, estimador, ventana=252, frecuencia="trimestral")

    pd.testing.assert_series_equal(base["valor"].loc[:corte], nuevo["valor"].loc[:corte])
    pd.testing.assert_frame_equal(pesos_base.loc[:corte], pesos_nuevo.loc[:corte])


def test_walk_forward_pesos_iguales_coincide_con_rebalanceo(precios: pd.DataFrame) -> None:
    estimador = crear_estimador_pesos("pesos_iguales")
    wf, _ = backtest_walk_forward(precios, estimador, frecuencia="trimestral", costo_transaccion=0.001)
    fijo = backtest_rebalanceo(
        precios.loc[wf.index[0]:], pd.Series(0.25, index=precios.columns), "trimestral", 0.001
    )
    np.testing.assert_allclose(wf["valor"].values, fijo["valor"].values)


def test_walk_forward_ventana_expansiva(precios: pd.DataFrame) -> None:
    tamanos = []

    def espia(muestra: pd.DataFrame) -> pd.Series:
        tamanos.append(len(muestra))
        return pd.Series(1 / muestra.shape[1], index=muestra.columns)

    backtest_walk_forward(precios, espia, ventana=None, frecuencia="trimestral")
    assert tamanos == sorted(tamanos) and tamanos[-1] > tamanos[0]


def test_walk_forward_mantiene_pesos_si_falla_el_optimizador(precios: pd.DataFrame) -> None:
    llamadas = {"n": 0}

    def fragil(muestra: pd.DataFrame) -> pd.Series:
        llamadas["n"] += 1
        if llamadas["n"] == 3:
            raise RuntimeError("no convergió")
        return pd.Series([0.4, 0.3, 0.2, 0.1], index=muestra.columns)

    with pytest.warns(UserWarning, match="Estimación fallida"):
        resultado, historial = backtest_walk_forward(precios, fragil, frecuencia="trimestral")
    assert resultado.attrs["fallos_estimacion"] == 1
    assert len(historial) == llamadas["n"]


def test_walk_forward_datos_insuficientes(precios: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        backtest_walk_forward(precios.iloc[:100], crear_estimador_pesos("pesos_iguales"))


def test_rotacion_anual_no_negativa(precios: pd.DataFrame) -> None:
    resultado, _ = backtest_walk_forward(precios, crear_estimador_pesos("min_volatilidad"))
    assert rotacion_anual(resultado) >= 0


# ---------------------------------------------------------------------------
# Liquidez remunerada en la estrategia de señal
# ---------------------------------------------------------------------------


def test_liquidez_rinde_tasa_libre_de_riesgo(precios: pd.DataFrame) -> None:
    serie = precios["A"]
    rf = pd.Series(0.0002, index=serie.index)
    resultado = backtest_senal(serie, pd.Series(0, index=serie.index), costo_transaccion=0.0, rf_diaria=rf)
    np.testing.assert_allclose(resultado["retorno_estrategia"].values, 0.0002)


# ---------------------------------------------------------------------------
# Significancia estadística
# ---------------------------------------------------------------------------


def test_bootstrap_detecta_diferencia_real() -> None:
    from src.backtesting import bootstrap_diferencia_sharpe

    rng = np.random.default_rng(3)
    indice = pd.bdate_range("2015-01-01", periods=2500)
    buena = pd.Series(rng.normal(0.0015, 0.01, 2500), index=indice)
    mala = pd.Series(rng.normal(-0.0005, 0.01, 2500), index=indice)
    resultado = bootstrap_diferencia_sharpe(buena, mala, n_simulaciones=500)
    assert resultado["p_valor"] < 0.01
    assert resultado["ic_inferior"] > 0


def test_bootstrap_no_rechaza_estrategias_iguales() -> None:
    from src.backtesting import bootstrap_diferencia_sharpe

    rng = np.random.default_rng(4)
    indice = pd.bdate_range("2015-01-01", periods=1500)
    comun = rng.normal(0.0004, 0.01, 1500)
    a = pd.Series(comun + rng.normal(0, 0.002, 1500), index=indice)
    b = pd.Series(comun + rng.normal(0, 0.002, 1500), index=indice)
    resultado = bootstrap_diferencia_sharpe(a, b, n_simulaciones=500)
    assert resultado["ic_inferior"] < 0 < resultado["ic_superior"]


# ---------------------------------------------------------------------------
# Máximo Sharpe convexo
# ---------------------------------------------------------------------------


def test_max_sharpe_convexo_coincide_con_busqueda_directa(precios: pd.DataFrame) -> None:
    """El óptimo convexo debe tener un Sharpe ≥ al de una optimización directa del cociente."""
    from scipy.optimize import minimize

    retornos = calcular_retornos(precios)
    mu, cov = estadisticas_anuales(retornos)
    pesos = optimizar_max_sharpe(retornos, 0.01)
    sharpe_convexo = (pesos.values @ mu.values - 0.01) / np.sqrt(pesos.values @ cov.values @ pesos.values)

    def negativo(w: np.ndarray) -> float:
        return -(w @ mu.values - 0.01) / np.sqrt(w @ cov.values @ w)

    directo = minimize(negativo, np.full(4, 0.25), method="SLSQP", bounds=[(0, 1)] * 4,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    assert sharpe_convexo >= -directo.fun - 1e-6


def test_max_sharpe_respeta_tope_en_formulacion_convexa(precios: pd.DataFrame) -> None:
    pesos = optimizar_max_sharpe(calcular_retornos(precios), 0.01, peso_max=0.3)
    assert pesos.max() <= 0.3 + 1e-6
    assert pesos.sum() == pytest.approx(1.0)


def test_max_sharpe_sin_exceso_positivo_devuelve_min_vol(precios: pd.DataFrame) -> None:
    from src.portfolio import optimizar_min_volatilidad

    retornos = calcular_retornos(precios)
    with pytest.warns(UserWarning, match="mínima volatilidad"):
        pesos = optimizar_max_sharpe(retornos, tasa_libre_riesgo=5.0)
    pd.testing.assert_series_equal(pesos, optimizar_min_volatilidad(retornos), atol=1e-6)


def test_max_sharpe_converge_en_universo_dificil() -> None:
    """Activos con varianzas muy distintas (divisas vs. cripto) no deben romper el optimizador."""
    rng = np.random.default_rng(11)
    vols = np.array([0.004, 0.006, 0.01, 0.015, 0.02, 0.04, 0.05, 0.008, 0.012])
    medias = np.array([0.0, 0.0001, 0.0004, 0.0005, 0.0007, 0.002, 0.0003, 0.0002, 0.0004])
    retornos = pd.DataFrame(rng.normal(medias, vols, size=(504, 9)), columns=[f"X{i}" for i in range(9)])
    for tope in (1.0, 0.25, 0.15):
        pesos = optimizar_max_sharpe(retornos, 0.03, peso_max=tope, cov_estimador="ledoit_wolf", contraccion_mu=0.5)
        assert pesos.sum() == pytest.approx(1.0)


def test_max_sharpe_conjunto_factible_estrecho() -> None:
    """Solo dos activos superan la tasa y el tope obliga a incluir otros (caso real de jul-2023)."""
    rng = np.random.default_rng(5)
    medias = np.array([0.00045, 0.0003, 0.0002, 0.0002, 0.0, 0.0001, 0.0001])
    retornos = pd.DataFrame(
        rng.normal(medias, [0.02, 0.018, 0.012, 0.01, 0.04, 0.015, 0.02], size=(504, 7)),
        columns=list("ABCDEFG"),
    )
    mu, _ = estadisticas_anuales(retornos, "ledoit_wolf", 0.5)
    rf = float(np.sort(mu.values)[-3]) + 1e-4   # solo los 2 mejores superan la tasa
    pesos = optimizar_max_sharpe(retornos, rf, 0.25, "ledoit_wolf", 0.5)
    assert pesos.max() <= 0.25 + 1e-6
    assert pesos.sum() == pytest.approx(1.0)
    assert float(pesos.values @ mu.values) > rf
