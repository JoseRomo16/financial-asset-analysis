"""Exportación de resultados a un modelo estrella en CSV para Power BI.

Genera en ``powerbi/data/`` tablas en formato largo (*tidy*), listas para
importar con "Obtener datos → Texto/CSV" y relacionar por ``ticker`` y
``fecha``. El modelo y las medidas DAX sugeridas están en
``powerbi/README.md``.

Tablas:
- ``dim_activo``: metadatos de cada ticker.
- ``dim_fecha``: calendario (año, trimestre, mes, día de la semana).
- ``fact_precios``: precio, retorno, retorno acumulado, drawdown y
  volatilidad rodante por ticker y fecha.
- ``fact_metricas``: resumen de métricas por ticker (incluye CVaR).
- ``fact_pesos``: pesos de los portafolios optimizados (opcional).
- ``fact_frontera``: puntos de la frontera eficiente (opcional).
- ``fact_backtest``: valor de cada estrategia por fecha (opcional).
- ``fact_pesos_historicos``: pesos de cada estrategia walk-forward en cada
  rebalanceo (opcional).
- ``fact_macro``: series FRED en formato largo (opcional).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from src.data_loader import ACTIVOS_INFO
from src.metrics import (
    calcular_drawdown,
    calcular_retornos,
    calcular_volatilidad,
    resumen_metricas,
)

RUTA_PROYECTO: Path = Path(__file__).resolve().parent.parent
RUTA_POWERBI: Path = RUTA_PROYECTO / "powerbi" / "data"


def _a_formato_largo(df: pd.DataFrame, nombre_valor: str) -> pd.DataFrame:
    """Pasa un panel fecha × ticker a filas (fecha, ticker, valor)."""
    largo = df.copy()
    largo.index.name = "fecha"
    largo.columns.name = "ticker"
    return largo.stack(future_stack=True).rename(nombre_valor).reset_index()


def construir_dim_fecha(indice: pd.DatetimeIndex) -> pd.DataFrame:
    """Tabla calendario continua entre la primera y la última fecha."""
    fechas = pd.date_range(indice.min(), indice.max(), freq="D")
    return pd.DataFrame(
        {
            "fecha": fechas,
            "anio": fechas.year,
            "trimestre": fechas.quarter,
            "mes": fechas.month,
            "nombre_mes": fechas.strftime("%Y-%m"),
            "dia_semana": fechas.dayofweek + 1,
            "es_habil": fechas.dayofweek < 5,
        }
    )


def construir_fact_precios(precios: pd.DataFrame, ventana_vol: int = 21) -> pd.DataFrame:
    """Métricas diarias por activo en formato largo."""
    retornos = calcular_retornos(precios)
    paneles = {
        "precio": precios,
        "retorno": retornos,
        "retorno_acumulado": (1 + retornos).cumprod() - 1,
        "drawdown": calcular_drawdown(retornos),
        "volatilidad_21d": calcular_volatilidad(retornos, ventana=ventana_vol),
    }
    tabla: Optional[pd.DataFrame] = None
    for nombre, panel in paneles.items():
        largo = _a_formato_largo(panel, nombre)
        tabla = largo if tabla is None else tabla.merge(largo, on=["fecha", "ticker"], how="left")
    return tabla.dropna(subset=["precio"])


def exportar_modelo_powerbi(
    precios: pd.DataFrame,
    tasa_libre_riesgo: float = 0.05,
    pesos: Optional[pd.DataFrame] = None,
    frontera: Optional[pd.DataFrame] = None,
    backtest: Optional[pd.DataFrame] = None,
    macro: Optional[pd.DataFrame] = None,
    pesos_historicos: Optional[Dict[str, pd.DataFrame]] = None,
    carpeta: Optional[Path] = None,
) -> Dict[str, Path]:
    """Escribe todas las tablas del modelo en CSV (UTF-8, separador coma).

    Parameters
    ----------
    precios : pd.DataFrame
        Panel de precios procesado (fecha × ticker).
    tasa_libre_riesgo : float
        Tasa usada para el Sharpe de ``fact_metricas``.
    pesos : pd.DataFrame, opcional
        Índice = ticker, columnas = portafolios (p. ej. "max_sharpe").
    frontera : pd.DataFrame, opcional
        Salida de ``calcular_frontera_eficiente``.
    backtest : pd.DataFrame, opcional
        Índice = fecha, columnas = estrategias (valor base 1).
    macro : pd.DataFrame, opcional
        Series FRED (índice = fecha).
    pesos_historicos : dict[str, pd.DataFrame], opcional
        Estrategia → historial de pesos (índice = fecha de rebalanceo,
        columnas = tickers), como lo devuelve ``backtest_walk_forward``.
    carpeta : Path, opcional
        Destino; por defecto ``powerbi/data/``.

    Returns
    -------
    dict[str, Path]
        Nombre de la tabla → ruta del archivo escrito.
    """
    carpeta = Path(carpeta) if carpeta is not None else RUTA_POWERBI
    carpeta.mkdir(parents=True, exist_ok=True)

    tablas: Dict[str, pd.DataFrame] = {}
    tablas["dim_activo"] = pd.DataFrame(
        [
            {"ticker": t, **ACTIVOS_INFO.get(t, {"nombre": t, "tipo": "Otro", "region": "N/D"})}
            for t in precios.columns
        ]
    )
    tablas["dim_fecha"] = construir_dim_fecha(pd.DatetimeIndex(precios.index))
    tablas["fact_precios"] = construir_fact_precios(precios)
    tablas["fact_metricas"] = resumen_metricas(
        calcular_retornos(precios), tasa_libre_riesgo
    ).reset_index()

    if pesos is not None:
        p = pesos.copy()
        p.index.name = "ticker"
        p.columns.name = "portafolio"
        tablas["fact_pesos"] = p.stack().rename("peso").reset_index()
    if frontera is not None:
        tablas["fact_frontera"] = frontera.reset_index(drop=True).rename_axis("punto").reset_index()
    if backtest is not None:
        b = backtest.copy()
        b.index.name = "fecha"
        b.columns.name = "estrategia"
        tablas["fact_backtest"] = b.stack().rename("valor").reset_index()
    if macro is not None:
        m = macro.copy()
        m.index.name = "fecha"
        m.columns.name = "serie"
        tablas["fact_macro"] = m.stack().rename("valor").reset_index()

    if pesos_historicos:
        partes = []
        for estrategia, historial in pesos_historicos.items():
            h = historial.copy()
            h.index.name = "fecha"
            h.columns.name = "ticker"
            largo = h.stack().rename("peso").reset_index()
            largo.insert(0, "estrategia", estrategia)
            partes.append(largo)
        tablas["fact_pesos_historicos"] = pd.concat(partes, ignore_index=True)

    rutas: Dict[str, Path] = {}
    for nombre, tabla in tablas.items():
        ruta = carpeta / f"{nombre}.csv"
        tabla.to_csv(ruta, index=False, date_format="%Y-%m-%d")
        rutas[nombre] = ruta
    return rutas
