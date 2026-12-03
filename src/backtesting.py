"""Backtesting vectorizado de estrategias simples.

Dos familias de estrategias:

1. **Cruce de medias móviles** sobre un activo: largo cuando la media corta
   supera a la larga, en liquidez (retorno 0) en caso contrario.
2. **Rebalanceo periódico** de un portafolio multi-activo hacia pesos
   objetivo (mensual, trimestral, anual o nunca = buy & hold).
3. **Walk-forward**: en cada rebalanceo los pesos se reestiman solo con la
   ventana de datos anterior a esa fecha (validación fuera de muestra).

Reglas para evitar sesgos:
- La señal de un día se ejecuta al día siguiente (``shift(1)``), así no
  hay *look-ahead bias*.
- Cada cambio de posición paga ``costo_transaccion`` sobre el monto operado.
"""

from __future__ import annotations

import warnings
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.metrics import DIAS_HABILES, resumen_metricas

FRECUENCIAS_REBALANCEO: Dict[str, Optional[str]] = {
    "mensual": "M",
    "trimestral": "Q",
    "anual": "Y",
    "nunca": None,
}


def _asegurar_series(precios: Union[pd.Series, pd.DataFrame]) -> pd.Series:
    """Acepta una Series o un DataFrame de una sola columna."""
    if isinstance(precios, pd.DataFrame):
        if precios.shape[1] != 1:
            raise ValueError("Se esperaba un único activo (una columna).")
        return precios.iloc[:, 0]
    return precios


def senal_cruce_medias(
    precios: Union[pd.Series, pd.DataFrame], corta: int = 50, larga: int = 200
) -> pd.Series:
    """Señal 1/0 del cruce de medias móviles simples.

    Parameters
    ----------
    precios : pd.Series
        Precios de un activo.
    corta, larga : int
        Ventanas (en días) de las medias móviles. ``corta < larga``.

    Returns
    -------
    pd.Series
        1 = invertido, 0 = fuera del mercado. Es la señal calculada al
        cierre del día *t*; la posición efectiva se aplica en *t + 1*.
    """
    if corta >= larga:
        raise ValueError("La ventana corta debe ser menor que la larga.")
    precios = _asegurar_series(precios)
    media_corta = precios.rolling(corta).mean()
    media_larga = precios.rolling(larga).mean()
    # Antes de tener `larga` observaciones no hay señal válida → fuera (0).
    senal = (media_corta > media_larga).astype(int)
    senal[media_larga.isna()] = 0
    return senal.rename("senal")


def backtest_senal(
    precios: Union[pd.Series, pd.DataFrame],
    senal: pd.Series,
    costo_transaccion: float = 0.001,
    rf_diaria: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Backtest de una señal long/flat sobre un activo.

    Parameters
    ----------
    precios : pd.Series
        Precios del activo.
    senal : pd.Series
        Señal 0/1 (o fracción de exposición entre 0 y 1) al cierre de cada día.
    costo_transaccion : float
        Costo proporcional por unidad operada (0.001 = 10 pb).
    rf_diaria : pd.Series, opcional
        Tasa libre de riesgo diaria (decimal). Si se indica, la fracción no
        invertida rinde esa tasa (liquidez en T-Bills) en lugar de 0%; ver
        :func:`src.macro_data.tasa_libre_riesgo_diaria`.

    Returns
    -------
    pd.DataFrame
        Columnas ``retorno_activo``, ``posicion``, ``retorno_estrategia``,
        ``valor_estrategia`` y ``valor_buy_hold`` (base 1).
    """
    precios = _asegurar_series(precios)
    retorno_activo = precios.pct_change().fillna(0.0)
    # Ejecutamos al día siguiente para no usar información futura.
    posicion = senal.reindex(precios.index).shift(1).fillna(0.0)
    rotacion = posicion.diff().abs().fillna(posicion.abs())
    retorno_estrategia = posicion * retorno_activo - rotacion * costo_transaccion
    if rf_diaria is not None:
        # El rendimiento de la liquidez del día t se conoce desde t − 1: sin look-ahead.
        rf = rf_diaria.reindex(precios.index).ffill().fillna(0.0)
        retorno_estrategia = retorno_estrategia + (1 - posicion) * rf

    resultado = pd.DataFrame(
        {
            "retorno_activo": retorno_activo,
            "posicion": posicion,
            "retorno_estrategia": retorno_estrategia,
        }
    )
    resultado["valor_estrategia"] = (1 + retorno_estrategia).cumprod()
    resultado["valor_buy_hold"] = (1 + retorno_activo).cumprod()
    return resultado


def backtest_cruce_medias(
    precios: Union[pd.Series, pd.DataFrame],
    corta: int = 50,
    larga: int = 200,
    costo_transaccion: float = 0.001,
    rf_diaria: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Atajo: genera la señal de cruce de medias y ejecuta el backtest."""
    senal = senal_cruce_medias(precios, corta, larga)
    return backtest_senal(precios, senal, costo_transaccion, rf_diaria)


def fechas_de_rebalanceo(indice: pd.DatetimeIndex, frecuencia: str) -> pd.DatetimeIndex:
    """Último día con datos de cada periodo (mes, trimestre o año)."""
    if frecuencia not in FRECUENCIAS_REBALANCEO:
        raise ValueError(
            f"Frecuencia '{frecuencia}' no válida. Usa: {list(FRECUENCIAS_REBALANCEO)}."
        )
    codigo = FRECUENCIAS_REBALANCEO[frecuencia]
    if codigo is None:
        return pd.DatetimeIndex([])
    indice = pd.DatetimeIndex(indice)
    return pd.DatetimeIndex(indice.to_series().groupby(indice.to_period(codigo)).max().values)


def _normalizar_pesos(pesos: pd.Series, columnas: pd.Index) -> np.ndarray:
    """Alinea los pesos a las columnas y los normaliza para que sumen 1."""
    pesos = pesos.reindex(columnas).fillna(0.0)
    if pesos.sum() <= 0:
        raise ValueError("Los pesos objetivo deben sumar un valor positivo.")
    return (pesos / pesos.sum()).values


def _simular_cartera(
    retornos: pd.DataFrame,
    pesos_iniciales: np.ndarray,
    fechas_rebalanceo: pd.DatetimeIndex,
    nuevos_pesos: Callable[[pd.Timestamp, np.ndarray], np.ndarray],
    costo_transaccion: float,
) -> pd.DataFrame:
    """Motor común: deriva diaria de pesos + rebalanceos con costo.

    El primer día se compra la cartera inicial (rotación 1). En cada fecha
    de rebalanceo, al cierre, se pasa de los pesos derivados a
    ``nuevos_pesos(fecha, pesos_actuales)`` pagando el costo sobre la rotación.
    """
    rebalanceos = set(fechas_rebalanceo)
    pesos = pesos_iniciales.copy()
    filas = []
    for i, (fecha, r) in enumerate(zip(retornos.index, retornos.values)):
        if i == 0:
            retorno_dia, rotacion = -costo_transaccion, 1.0
        else:
            bruto = float(pesos @ r)
            # Deriva de pesos por los movimientos de precio del día.
            pesos = pesos * (1 + r) / (1 + bruto)
            retorno_dia, rotacion = bruto, 0.0
        es_rebalanceo = i > 0 and pd.Timestamp(fecha) in rebalanceos
        if es_rebalanceo:
            objetivo = nuevos_pesos(pd.Timestamp(fecha), pesos)
            rotacion = float(np.abs(objetivo - pesos).sum())
            retorno_dia -= rotacion * costo_transaccion
            pesos = objetivo.copy()
        filas.append((fecha, retorno_dia, rotacion, es_rebalanceo))

    resultado = pd.DataFrame(
        filas, columns=["fecha", "retorno", "rotacion", "rebalanceo"]
    ).set_index("fecha")
    resultado["valor"] = (1 + resultado["retorno"]).cumprod()
    return resultado


def backtest_rebalanceo(
    precios: pd.DataFrame,
    pesos_objetivo: pd.Series,
    frecuencia: str = "mensual",
    costo_transaccion: float = 0.001,
) -> pd.DataFrame:
    """Simula un portafolio que vuelve a sus pesos objetivo periódicamente.

    Entre fechas de rebalanceo los pesos derivan con los precios. En cada
    rebalanceo (último día hábil del periodo) se paga el costo sobre la
    rotación ``Σ|w_objetivo − w_actual|``.

    Parameters
    ----------
    precios : pd.DataFrame
        Panel de precios, una columna por activo.
    pesos_objetivo : pd.Series
        Pesos por ticker; se normalizan para que sumen 1.
    frecuencia : {'mensual', 'trimestral', 'anual', 'nunca'}
        'nunca' equivale a buy & hold con los pesos iniciales.
    costo_transaccion : float
        Costo proporcional sobre el monto rebalanceado.

    Returns
    -------
    pd.DataFrame
        Columnas ``retorno``, ``valor``, ``rotacion`` y ``rebalanceo`` (bool).
    """
    fechas = fechas_de_rebalanceo(precios.index, frecuencia)
    objetivo = _normalizar_pesos(pesos_objetivo, precios.columns)
    retornos = precios.pct_change().fillna(0.0)
    return _simular_cartera(
        retornos, objetivo, fechas, lambda fecha, actuales: objetivo, costo_transaccion
    )


def backtest_walk_forward(
    precios: pd.DataFrame,
    estimador: Callable[[pd.DataFrame], pd.Series],
    ventana: Optional[int] = 504,
    frecuencia: str = "trimestral",
    costo_transaccion: float = 0.001,
    ventana_minima: int = 252,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest fuera de muestra con reestimación periódica de pesos.

    En cada fecha de rebalanceo *t* se llama a ``estimador`` con los retornos
    de la ventana ``(t − ventana, t]`` —solo información disponible al
    cierre de *t*— y la cartera pasa a esos pesos para el día *t + 1*.
    La simulación empieza en el primer rebalanceo con al menos
    ``ventana_minima`` observaciones (periodo de calentamiento).

    Parameters
    ----------
    precios : pd.DataFrame
        Panel de precios sin NaN, una columna por activo.
    estimador : Callable[[pd.DataFrame], pd.Series]
        Función retornos → pesos; ver :func:`src.portfolio.crear_estimador_pesos`.
    ventana : int o None
        Días hábiles usados en cada estimación (504 ≈ 2 años). ``None`` =
        ventana expansiva (todo el historial disponible a la fecha).
    frecuencia : {'mensual', 'trimestral', 'anual'}
        Frecuencia de reestimación y rebalanceo.
    costo_transaccion : float
        Costo proporcional sobre la rotación.
    ventana_minima : int
        Observaciones mínimas antes de la primera estimación.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        - Resultado diario (``retorno``, ``valor``, ``rotacion``,
          ``rebalanceo``) desde la primera estimación.
        - Historial de pesos objetivo: una fila por rebalanceo.

    Notes
    -----
    Si el optimizador falla en una fecha, se mantiene la cartera vigente
    (sin operar) y se emite un aviso.
    """
    if frecuencia == "nunca":
        raise ValueError("El walk-forward necesita una frecuencia de rebalanceo.")
    if ventana is not None and ventana < 2:
        raise ValueError("La ventana debe tener al menos 2 observaciones.")
    retornos = precios.pct_change()
    fechas = fechas_de_rebalanceo(precios.index, frecuencia)
    posiciones = {fecha: precios.index.get_loc(fecha) for fecha in fechas}
    validas = [f for f in fechas if posiciones[f] >= ventana_minima]
    if not validas:
        raise ValueError(
            f"No hay suficientes datos: se requieren más de {ventana_minima} observaciones."
        )
    inicio = validas[0]
    historial: List[pd.Series] = []
    fallos: List[pd.Timestamp] = []

    def estimar(fecha: pd.Timestamp, pesos_actuales: np.ndarray) -> np.ndarray:
        # Solo retornos hasta el cierre de `fecha` (inclusive): sin datos futuros.
        disponibles = retornos.loc[:fecha].iloc[1:]
        muestra = disponibles if ventana is None else disponibles.iloc[-ventana:]
        try:
            pesos = _normalizar_pesos(estimador(muestra), precios.columns)
        except (ValueError, RuntimeError) as error:
            fallos.append(fecha)
            warnings.warn(f"Estimación fallida el {fecha:%Y-%m-%d} ({error}); se mantienen los pesos.")
            pesos = pesos_actuales
        historial.append(pd.Series(pesos, index=precios.columns, name=fecha))
        return pesos

    # El primer día de la simulación compra los pesos estimados en `inicio`.
    pesos_iniciales = estimar(inicio, np.full(precios.shape[1], 1 / precios.shape[1]))
    tramo = retornos.loc[inicio:].copy()
    tramo.iloc[0] = 0.0  # el retorno del día `inicio` ocurrió antes de invertir
    resultado = _simular_cartera(
        tramo, pesos_iniciales, pd.DatetimeIndex(validas[1:]), estimar, costo_transaccion
    )
    historial_pesos = pd.DataFrame(historial)
    historial_pesos.index.name = "fecha"
    resultado.attrs["fallos_estimacion"] = len(fallos)
    return resultado, historial_pesos


def rotacion_anual(resultado: pd.DataFrame) -> float:
    """Rotación media anual (Σ|Δw| por año), excluyendo la compra inicial."""
    rotacion = resultado["rotacion"].iloc[1:].sum()
    anios = max(len(resultado) - 1, 1) / DIAS_HABILES
    return float(rotacion / anios)


def comparar_estrategias(
    retornos_estrategias: Dict[str, pd.Series], tasa_libre_riesgo: float = 0.05
) -> pd.DataFrame:
    """Tabla de métricas (Sharpe, drawdown, CVaR…) para varias estrategias.

    Parameters
    ----------
    retornos_estrategias : dict[str, pd.Series]
        Nombre de la estrategia → serie de retornos diarios.
    """
    panel = pd.DataFrame(retornos_estrategias)
    resumen = resumen_metricas(panel, tasa_libre_riesgo)
    resumen.index.name = "estrategia"
    return resumen


def sharpe_simple(retornos: Union[pd.Series, np.ndarray], rf_diaria: float = 0.0) -> float:
    """Sharpe anualizado aritmético: ``mean(r − rf) / std(r) · √252``."""
    exceso = np.asarray(retornos, dtype=float) - rf_diaria
    desv = exceso.std(ddof=1)
    return float(exceso.mean() / desv * np.sqrt(DIAS_HABILES)) if desv > 0 else np.nan


def bootstrap_diferencia_sharpe(
    retornos_a: pd.Series,
    retornos_b: pd.Series,
    n_simulaciones: int = 2000,
    tamano_bloque: int = 21,
    rf_diaria: float = 0.0,
    semilla: Optional[int] = 42,
) -> Dict[str, float]:
    """¿Es la diferencia de Sharpe entre dos estrategias distinguible del ruido?

    Usa un *bootstrap* circular por bloques sobre los pares de retornos
    diarios: remuestrea bloques de ``tamano_bloque`` días consecutivos (la
    misma fecha para ambas estrategias), lo que conserva la autocorrelación,
    la volatilidad agrupada y la correlación entre estrategias.

    Returns
    -------
    dict[str, float]
        ``diferencia`` (Sharpe A − Sharpe B observado), ``ic_inferior`` e
        ``ic_superior`` (intervalo percentil al 95%) y ``p_valor`` bilateral
        aproximado para H0: diferencia = 0.
    """
    pares = pd.concat([retornos_a, retornos_b], axis=1, join="inner").dropna().values
    n = len(pares)
    if n < 2 * tamano_bloque:
        raise ValueError("Muy pocas observaciones para el tamaño de bloque elegido.")
    observada = sharpe_simple(pares[:, 0], rf_diaria) - sharpe_simple(pares[:, 1], rf_diaria)

    rng = np.random.default_rng(semilla)
    n_bloques = int(np.ceil(n / tamano_bloque))
    desplazamientos = np.arange(tamano_bloque)
    diferencias = np.empty(n_simulaciones)
    for k in range(n_simulaciones):
        inicios = rng.integers(0, n, size=n_bloques)
        indices = ((inicios[:, None] + desplazamientos) % n).ravel()[:n]
        muestra = pares[indices]
        diferencias[k] = sharpe_simple(muestra[:, 0], rf_diaria) - sharpe_simple(muestra[:, 1], rf_diaria)

    # p-valor: fracción de réplicas que cruzan el cero (bilateral).
    p_valor = 2 * min((diferencias <= 0).mean(), (diferencias >= 0).mean())
    return {
        "diferencia": observada,
        "ic_inferior": float(np.percentile(diferencias, 2.5)),
        "ic_superior": float(np.percentile(diferencias, 97.5)),
        "p_valor": float(min(p_valor, 1.0)),
    }
