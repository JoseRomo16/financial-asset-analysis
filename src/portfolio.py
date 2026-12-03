"""Optimización de portafolio media-varianza (Markowitz).

Incluye simulación Monte Carlo de portafolios aleatorios, optimización
numérica (máximo Sharpe y mínima volatilidad) y la construcción de la
frontera eficiente con restricciones *long-only* (pesos ≥ 0, suma = 1) y un
peso máximo opcional por activo.

Las estadísticas se anualizan con 252 días hábiles: ``μ = mean · 252`` y
``Σ = cov · 252``. Conviene usar retornos sobre días hábiles comunes (ver
:func:`src.data_loader.filtrar_dias_habiles`) para no mezclar calendarios de
cripto (7 días) y acciones (5 días).
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, minimize

from src.metrics import DIAS_HABILES

DataFrameLike = Union[pd.DataFrame, pd.Series]


def _asegurar_dataframe(datos: DataFrameLike) -> pd.DataFrame:
    """Convierte una Series en DataFrame de una columna."""
    if isinstance(datos, pd.Series):
        nombre = datos.name if datos.name is not None else "activo"
        return datos.to_frame(name=str(nombre))
    return datos


ESTIMADORES_COV = ("muestral", "ledoit_wolf")


def covarianza_ledoit_wolf(retornos: DataFrameLike) -> Tuple[pd.DataFrame, float]:
    """Covarianza diaria con contracción de Ledoit-Wolf sobre las correlaciones.

    La covarianza muestral es ruidosa cuando hay pocos datos por parámetro y
    el optimizador "explota" ese ruido (pesos extremos). Aquí se aplica el
    estimador de Ledoit-Wolf (2004) a los retornos **estandarizados**: la
    matriz de correlaciones se contrae hacia la identidad con la intensidad
    óptima ``δ*`` y luego se reescala con las volatilidades muestrales, de
    modo que las varianzas individuales no se alteran.

    Returns
    -------
    tuple[pd.DataFrame, float]
        ``(cov_diaria, intensidad)`` con ``intensidad`` ∈ [0, 1]
        (0 = muestral, 1 = activos incorrelacionados).
    """
    retornos = _asegurar_dataframe(retornos).dropna()
    n, p = retornos.shape
    if n < 2:
        raise ValueError("Se necesitan al menos 2 observaciones.")
    desv = retornos.std(ddof=0).values
    if np.any(desv == 0):
        raise ValueError("Hay activos con varianza cero en la ventana.")
    x = ((retornos - retornos.mean()) / desv).values
    muestral = x.T @ x / n                       # matriz de correlaciones
    objetivo = np.eye(p)                         # traza(S)/p = 1 tras estandarizar
    d2 = np.sum((muestral - objetivo) ** 2) / p
    # Varianza estimada de los elementos de S: Σ_k ‖x_k x_kᵀ − S‖² / (n² p).
    normas4 = np.sum(np.sum(x**2, axis=1) ** 2)
    b2 = (normas4 - n * np.sum(muestral**2)) / (n**2 * p)
    intensidad = float(np.clip(b2 / d2, 0.0, 1.0)) if d2 > 0 else 1.0
    correlacion = intensidad * objetivo + (1 - intensidad) * muestral
    cov = correlacion * np.outer(desv, desv) * n / (n - 1)
    return pd.DataFrame(cov, index=retornos.columns, columns=retornos.columns), intensidad


def estadisticas_anuales(
    retornos: DataFrameLike,
    cov_estimador: str = "muestral",
    contraccion_mu: float = 0.0,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Vector de retornos esperados y matriz de covarianzas anualizados.

    Parameters
    ----------
    retornos : DataFrameLike
        Retornos diarios aritméticos. Se eliminan las filas con algún NaN
        para que todas las estimaciones usen la misma muestra.
    cov_estimador : {'muestral', 'ledoit_wolf'}
        Estimador de la matriz de covarianzas.
    contraccion_mu : float
        Fracción en [0, 1] con la que cada retorno esperado se acerca a la
        media de todos los activos (contracción tipo James-Stein). 0 = media
        histórica pura; 1 = todos los activos con el mismo μ (el máximo
        Sharpe pasa a depender solo del riesgo).

    Returns
    -------
    tuple[pd.Series, pd.DataFrame]
        ``(mu, cov)`` anualizados.
    """
    if cov_estimador not in ESTIMADORES_COV:
        raise ValueError(f"cov_estimador debe ser uno de {ESTIMADORES_COV}.")
    if not 0.0 <= contraccion_mu <= 1.0:
        raise ValueError("contraccion_mu debe estar en [0, 1].")
    retornos = _asegurar_dataframe(retornos).dropna()
    if retornos.empty:
        raise ValueError("No hay filas completas de retornos para estimar μ y Σ.")
    mu = retornos.mean() * DIAS_HABILES
    mu = (1 - contraccion_mu) * mu + contraccion_mu * mu.mean()
    if cov_estimador == "ledoit_wolf" and retornos.shape[1] > 1:
        cov = covarianza_ledoit_wolf(retornos)[0] * DIAS_HABILES
    else:
        cov = retornos.cov() * DIAS_HABILES
    return mu, cov


def rendimiento_portafolio(
    pesos: np.ndarray,
    mu: pd.Series,
    cov: pd.DataFrame,
    tasa_libre_riesgo: float = 0.05,
) -> Tuple[float, float, float]:
    """Retorno, volatilidad y Sharpe anualizados de un vector de pesos.

    Returns
    -------
    tuple[float, float, float]
        ``(retorno, volatilidad, sharpe)``.
    """
    pesos = np.asarray(pesos, dtype=float)
    retorno = float(pesos @ mu.values)
    volatilidad = float(np.sqrt(pesos @ cov.values @ pesos))
    sharpe = (retorno - tasa_libre_riesgo) / volatilidad if volatilidad > 0 else np.nan
    return retorno, volatilidad, sharpe


def _restricciones(n_activos: int, peso_max: float) -> Tuple[list, tuple]:
    """Restricción de presupuesto (suma 1) y límites long-only por activo."""
    if peso_max * n_activos < 1 - 1e-9:
        raise ValueError(
            f"peso_max={peso_max} es inviable con {n_activos} activos "
            "(la suma de pesos no puede llegar a 1)."
        )
    restricciones = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    limites = tuple((0.0, peso_max) for _ in range(n_activos))
    return restricciones, limites


def _optimizar(
    objetivo, n_activos: int, peso_max: float, restricciones_extra: Optional[list] = None
) -> np.ndarray:
    """Ejecuta SLSQP desde pesos iguales y valida la convergencia."""
    restricciones, limites = _restricciones(n_activos, peso_max)
    if restricciones_extra:
        restricciones = restricciones + restricciones_extra
    inicial = np.full(n_activos, 1 / n_activos)
    resultado = minimize(
        objetivo,
        inicial,
        method="SLSQP",
        bounds=limites,
        constraints=restricciones,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not resultado.success:
        raise RuntimeError(f"La optimización no convergió: {resultado.message}")
    # Limpiamos ruido numérico (pesos ~-1e-17) y renormalizamos.
    pesos = np.clip(resultado.x, 0, None)
    return pesos / pesos.sum()


def optimizar_max_sharpe(
    retornos: DataFrameLike,
    tasa_libre_riesgo: float = 0.05,
    peso_max: float = 1.0,
    cov_estimador: str = "muestral",
    contraccion_mu: float = 0.0,
) -> pd.Series:
    """Pesos del portafolio tangente (máximo ratio de Sharpe).

    Parameters
    ----------
    retornos : DataFrameLike
        Retornos diarios.
    tasa_libre_riesgo : float
        Tasa libre de riesgo anual en decimal.
    peso_max : float
        Peso máximo permitido por activo (1.0 = sin límite).
    cov_estimador, contraccion_mu
        Ver :func:`estadisticas_anuales`.

    Returns
    -------
    pd.Series
        Pesos por ticker que suman 1.
    """
    mu, cov = estadisticas_anuales(retornos, cov_estimador, contraccion_mu)
    n = len(mu)
    if n == 1:
        return pd.Series([1.0], index=mu.index, name="peso")
    _restricciones(n, peso_max)  # valida que el tope sea factible

    exceso = mu.values - tasa_libre_riesgo
    # Punto de partida factible: llenar hasta el tope los activos de mayor
    # exceso de retorno. Si ni esa cartera supera la tasa libre de riesgo,
    # el portafolio tangente no existe (todo Sharpe factible es negativo).
    inicial = np.zeros(n)
    restante = 1.0
    for i in np.argsort(-exceso):
        inicial[i] = min(peso_max, restante)
        restante -= inicial[i]
        if restante <= 1e-12:
            break
    if exceso @ inicial <= 0:
        warnings.warn(
            "Ninguna cartera factible tiene retorno esperado mayor que la tasa libre "
            "de riesgo; se devuelve el portafolio de mínima volatilidad."
        )
        return optimizar_min_volatilidad(retornos, peso_max, cov_estimador)

    # Reformulación convexa (Cornuejols y Tütüncü, 2007): maximizar
    # (μ−rf)ᵀw / √(wᵀΣw) equivale a  min yᵀΣy  s.a. (μ−rf)ᵀy = 1, y ≥ 0,
    # con w = y / Σy. El tope w_i ≤ c se vuelve y_i ≤ c·Σy (homogéneo).
    # Es un problema cuadrático convexo: converge de forma fiable, a
    # diferencia de maximizar el cociente directamente.
    sigma = cov.values
    restricciones = [
        {"type": "eq", "fun": lambda y: exceso @ y - 1.0, "jac": lambda y: exceso},
    ]
    if peso_max < 1.0:
        restricciones.append({
            "type": "ineq",
            "fun": lambda y: peso_max * y.sum() - y,
            "jac": lambda y: peso_max * np.ones((n, n)) - np.eye(n),
        })
    inicial = inicial / (exceso @ inicial)
    resultado = minimize(
        lambda y: float(y @ sigma @ y),
        inicial,
        jac=lambda y: 2 * sigma @ y,
        method="SLSQP",
        bounds=[(0.0, None)] * n,
        constraints=restricciones,
        options={"maxiter": 1000, "ftol": 1e-14},
    )
    if not resultado.success or resultado.x.sum() <= 0:
        # Respaldo: punto interior, más robusto cuando el conjunto factible
        # es estrecho (pocos activos superan la tasa libre de riesgo y el
        # tope obliga a incluir otros).
        matriz = np.vstack([exceso, peso_max * np.ones((n, n)) - np.eye(n)]) if peso_max < 1.0 else exceso[None, :]
        inferior = np.r_[1.0, np.zeros(matriz.shape[0] - 1)]
        superior = np.r_[1.0, np.full(matriz.shape[0] - 1, np.inf)]
        resultado = minimize(
            lambda y: float(y @ sigma @ y),
            inicial,
            jac=lambda y: 2 * sigma @ y,
            hess=lambda y: 2 * sigma,
            method="trust-constr",
            constraints=[LinearConstraint(matriz, inferior, superior)],
            bounds=Bounds(np.zeros(n), np.full(n, np.inf)),
            options={"gtol": 1e-10, "xtol": 1e-12, "maxiter": 5000},
        )
        if resultado.status not in (1, 2) or resultado.x.sum() <= 0:
            raise RuntimeError(f"La optimización no convergió: {resultado.message}")
    pesos = np.clip(resultado.x, 0, None)
    pesos = pesos / pesos.sum()
    if pesos.max() > peso_max + 1e-6:
        raise RuntimeError("La solución viola el tope por activo.")
    return pd.Series(pesos, index=mu.index, name="peso")


def optimizar_min_volatilidad(
    retornos: DataFrameLike, peso_max: float = 1.0, cov_estimador: str = "muestral"
) -> pd.Series:
    """Pesos del portafolio de mínima varianza global (long-only).

    No usa retornos esperados, solo Σ, por lo que es mucho menos sensible al
    error de estimación que el máximo Sharpe.
    """
    mu, cov = estadisticas_anuales(retornos, cov_estimador)
    if len(mu) == 1:
        return pd.Series([1.0], index=mu.index, name="peso")

    def varianza(w: np.ndarray) -> float:
        return float(w @ cov.values @ w)

    pesos = _optimizar(varianza, len(mu), peso_max)
    return pd.Series(pesos, index=mu.index, name="peso")


def contribucion_riesgo(pesos: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Fracción de la varianza total del portafolio que aporta cada activo.

    ``RC_i = w_i (Σw)_i / (wᵀΣw)``; las contribuciones suman 1.
    """
    w = pesos.reindex(cov.index).fillna(0.0).values
    marginal = cov.values @ w
    total = float(w @ marginal)
    return pd.Series(w * marginal / total, index=cov.index, name="contribucion_riesgo")


def optimizar_paridad_riesgo(
    retornos: DataFrameLike, cov_estimador: str = "muestral"
) -> pd.Series:
    """Portafolio de paridad de riesgo (*equal risk contribution*).

    Cada activo aporta la misma fracción de la varianza total. No requiere
    retornos esperados, el insumo más ruidoso de Markowitz. Se resuelve con
    la formulación convexa de Spinu (2013):
    ``min ½ yᵀΣy − (1/n) Σ ln y_i``, y luego ``w = y / Σy``.
    """
    _, cov = estadisticas_anuales(retornos, cov_estimador)
    n = len(cov)
    if n == 1:
        return pd.Series([1.0], index=cov.index, name="peso")
    sigma = cov.values

    def objetivo(y: np.ndarray) -> float:
        return 0.5 * float(y @ sigma @ y) - float(np.sum(np.log(y))) / n

    def gradiente(y: np.ndarray) -> np.ndarray:
        return sigma @ y - 1.0 / (n * y)

    inicial = 1.0 / np.sqrt(np.diag(sigma))      # inverso de la volatilidad
    resultado = minimize(
        objetivo, inicial, jac=gradiente, method="L-BFGS-B",
        bounds=[(1e-10, None)] * n, options={"maxiter": 2000},
    )
    if not resultado.success:
        raise RuntimeError(f"Paridad de riesgo no convergió: {resultado.message}")
    pesos = resultado.x / resultado.x.sum()
    return pd.Series(pesos, index=cov.index, name="peso")


ESTRATEGIAS_PORTAFOLIO = ("pesos_iguales", "min_volatilidad", "max_sharpe", "paridad_riesgo")


def crear_estimador_pesos(
    estrategia: str,
    tasa_libre_riesgo: Union[float, pd.Series] = 0.05,
    peso_max: float = 1.0,
    cov_estimador: str = "ledoit_wolf",
    contraccion_mu: float = 0.5,
) -> Callable[[pd.DataFrame], pd.Series]:
    """Fábrica de funciones ``retornos_ventana → pesos`` para el walk-forward.

    Parameters
    ----------
    estrategia : {'pesos_iguales', 'min_volatilidad', 'max_sharpe', 'paridad_riesgo'}
    tasa_libre_riesgo : float o pd.Series
        Si es una Series (tasa anual en decimal indexada por fecha, p. ej.
        el T-Bill de FRED), se usa el último valor conocido al cierre de la
        ventana: así el optimizador no ve tasas futuras.
    peso_max : float
        Tope por activo (aplica a mínima volatilidad y máximo Sharpe).
    cov_estimador : {'muestral', 'ledoit_wolf'}
    contraccion_mu : float
        Contracción de μ hacia la media (solo máximo Sharpe).
    """
    if estrategia not in ESTRATEGIAS_PORTAFOLIO:
        raise ValueError(f"Estrategia '{estrategia}' no válida. Usa: {ESTRATEGIAS_PORTAFOLIO}.")

    def tasa_vigente(fecha: pd.Timestamp) -> float:
        if isinstance(tasa_libre_riesgo, pd.Series):
            conocidas = tasa_libre_riesgo.loc[:fecha].dropna()
            return float(conocidas.iloc[-1]) if not conocidas.empty else 0.0
        return float(tasa_libre_riesgo)

    def estimar(retornos_ventana: pd.DataFrame) -> pd.Series:
        columnas = retornos_ventana.columns
        if estrategia == "pesos_iguales":
            return pd.Series(1 / len(columnas), index=columnas, name="peso")
        if estrategia == "min_volatilidad":
            return optimizar_min_volatilidad(retornos_ventana, peso_max, cov_estimador)
        if estrategia == "paridad_riesgo":
            return optimizar_paridad_riesgo(retornos_ventana, cov_estimador)
        return optimizar_max_sharpe(
            retornos_ventana,
            tasa_vigente(retornos_ventana.index[-1]),
            peso_max,
            cov_estimador,
            contraccion_mu,
        )

    estimar.__name__ = f"estimador_{estrategia}"
    return estimar


def simular_portafolios(
    retornos: DataFrameLike,
    n_portafolios: int = 5000,
    tasa_libre_riesgo: float = 0.05,
    semilla: Optional[int] = 42,
) -> pd.DataFrame:
    """Simulación Monte Carlo de portafolios long-only con pesos Dirichlet.

    Returns
    -------
    pd.DataFrame
        Una fila por portafolio con ``retorno``, ``volatilidad``, ``sharpe``
        y una columna de peso por ticker.
    """
    mu, cov = estadisticas_anuales(retornos)
    rng = np.random.default_rng(semilla)
    # Dirichlet(1) muestrea de forma uniforme sobre el simplex de pesos.
    pesos = rng.dirichlet(np.ones(len(mu)), size=n_portafolios)

    ret = pesos @ mu.values
    vol = np.sqrt(np.einsum("ij,jk,ik->i", pesos, cov.values, pesos))
    sharpe = np.where(vol > 0, (ret - tasa_libre_riesgo) / vol, np.nan)

    resultado = pd.DataFrame(pesos, columns=mu.index)
    resultado.insert(0, "sharpe", sharpe)
    resultado.insert(0, "volatilidad", vol)
    resultado.insert(0, "retorno", ret)
    return resultado


def calcular_frontera_eficiente(
    retornos: DataFrameLike,
    n_puntos: int = 40,
    peso_max: float = 1.0,
) -> pd.DataFrame:
    """Frontera eficiente: mínima volatilidad para cada retorno objetivo.

    Los retornos objetivo van desde el del portafolio de mínima varianza
    hasta el máximo alcanzable con la restricción ``peso_max``.

    Returns
    -------
    pd.DataFrame
        Una fila por punto con ``retorno``, ``volatilidad`` y los pesos.
    """
    mu, cov = estadisticas_anuales(retornos)
    n = len(mu)
    if n == 1:
        r, v, _ = rendimiento_portafolio(np.array([1.0]), mu, cov)
        return pd.DataFrame({"retorno": [r], "volatilidad": [v], mu.index[0]: [1.0]})

    pesos_min_var = optimizar_min_volatilidad(retornos, peso_max).values
    ret_min = float(pesos_min_var @ mu.values)

    # Retorno máximo factible: llenar los activos de mayor μ hasta peso_max.
    restante, ret_max = 1.0, 0.0
    for valor in mu.sort_values(ascending=False).values:
        asignado = min(peso_max, restante)
        ret_max += asignado * valor
        restante -= asignado
        if restante <= 1e-12:
            break

    filas = []
    for objetivo in np.linspace(ret_min, ret_max, n_puntos):
        restriccion = [{"type": "eq", "fun": lambda w, o=objetivo: w @ mu.values - o}]
        try:
            pesos = _optimizar(
                lambda w: float(w @ cov.values @ w), n, peso_max, restriccion
            )
        except RuntimeError:
            continue  # Punto numéricamente inviable: se omite.
        r, v, _ = rendimiento_portafolio(pesos, mu, cov)
        filas.append([r, v, *pesos])

    return pd.DataFrame(filas, columns=["retorno", "volatilidad", *mu.index])


def retornos_portafolio(retornos: DataFrameLike, pesos: pd.Series) -> pd.Series:
    """Serie de retornos diarios de un portafolio con pesos fijos (rebalanceo diario)."""
    retornos = _asegurar_dataframe(retornos)
    pesos = pesos.reindex(retornos.columns).fillna(0.0)
    return retornos.fillna(0.0) @ pesos
