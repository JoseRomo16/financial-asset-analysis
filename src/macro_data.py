"""Datos macroeconómicos desde FRED (Federal Reserve Bank of St. Louis).

Usa el endpoint CSV público ``fredgraph.csv``, que no requiere API key.
Sirve para:
- Obtener una tasa libre de riesgo observada (T-Bill 3 meses) en lugar de
  un 5% fijo en el Sharpe.
- Calcular inflación interanual y convertir retornos nominales en reales.
- Cruzar el desempeño de los activos con tasas e inflación.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Union

import pandas as pd

from src.metrics import DIAS_HABILES

RUTA_PROYECTO: Path = Path(__file__).resolve().parent.parent
RUTA_DATA_RAW: Path = RUTA_PROYECTO / "data" / "raw"
RUTA_DATA_PROCESSED: Path = RUTA_PROYECTO / "data" / "processed"

URL_FRED_CSV: str = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# Series por defecto: tasas de corto/largo plazo, política monetaria e inflación.
SERIES_FRED_DEFAULT: Dict[str, str] = {
    "DGS3MO": "Tesoro EE.UU. 3 meses (%)",
    "DGS10": "Tesoro EE.UU. 10 años (%)",
    "FEDFUNDS": "Tasa de fondos federales (%)",
    "CPIAUCSL": "IPC EE.UU. (índice 1982-84=100)",
    "VIXCLS": "Índice de volatilidad VIX",
}


def _descargar_texto(url: str, timeout: int = 30) -> str:
    """Descarga el contenido de una URL como texto UTF-8.

    Se usa el User-Agent por defecto de ``urllib``: FRED corta la conexión
    con algunos User-Agent personalizados.
    """
    with urllib.request.urlopen(url, timeout=timeout) as respuesta:
        return respuesta.read().decode("utf-8")


def leer_csv_fred(texto: str) -> pd.DataFrame:
    """Parsea el CSV de FRED a un DataFrame numérico con índice de fechas.

    FRED marca los faltantes con celdas vacías o con ``"."`` según la
    versión del endpoint; ambos se convierten en ``NaN``.
    """
    df = pd.read_csv(io.StringIO(texto), na_values=["."])
    columna_fecha = df.columns[0]  # 'observation_date' o 'DATE'
    df[columna_fecha] = pd.to_datetime(df[columna_fecha])
    df = df.set_index(columna_fecha).apply(pd.to_numeric, errors="coerce")
    df.index.name = "fecha"
    return df


def descargar_series_fred(
    series: Optional[Iterable[str]] = None,
    inicio: str = "2020-01-01",
    fin: Optional[str] = None,
    guardar: bool = True,
    descargador: Callable[[str], str] = _descargar_texto,
) -> pd.DataFrame:
    """Descarga una o varias series de FRED y las une por fecha.

    Parameters
    ----------
    series : Iterable[str], opcional
        Códigos FRED (p. ej. ``["DGS3MO", "CPIAUCSL"]``). Por defecto
        :data:`SERIES_FRED_DEFAULT`.
    inicio, fin : str
        Rango de fechas 'YYYY-MM-DD'. ``fin=None`` = último dato disponible.
    guardar : bool
        Si es ``True`` guarda ``data/raw/macro_fred.csv``.
    descargador : Callable[[str], str]
        Función URL → texto. Se puede sustituir en pruebas para no usar red.

    Returns
    -------
    pd.DataFrame
        Una columna por serie. Las frecuencias se mezclan (diaria y mensual),
        así que habrá NaN; usar :func:`alinear_macro_a_diario` para combinar.
    """
    codigos = list(series) if series is not None else list(SERIES_FRED_DEFAULT)
    if not codigos:
        raise ValueError("Debes indicar al menos una serie FRED.")

    tablas = []
    for codigo in codigos:
        url = f"{URL_FRED_CSV}?id={codigo}&cosd={inicio}"
        if fin is not None:
            url += f"&coed={fin}"
        tablas.append(leer_csv_fred(descargador(url)))

    macro = pd.concat(tablas, axis=1).sort_index()
    macro = macro.loc[inicio:fin] if fin else macro.loc[inicio:]

    if guardar:
        RUTA_DATA_RAW.mkdir(parents=True, exist_ok=True)
        macro.to_csv(RUTA_DATA_RAW / "macro_fred.csv")
    return macro


def alinear_macro_a_diario(macro: pd.DataFrame, indice: pd.DatetimeIndex) -> pd.DataFrame:
    """Lleva series macro (diarias o mensuales) al calendario de los precios.

    Usa el último dato publicado a cada fecha (forward fill), por lo que no
    introduce información futura.
    """
    union = macro.index.union(indice)
    return macro.reindex(union).ffill().reindex(indice)


def tasa_libre_riesgo_media(macro: pd.DataFrame, serie: str = "DGS3MO") -> float:
    """Tasa libre de riesgo anual promedio del periodo, en decimal.

    Las tasas de FRED vienen en porcentaje (4.5 = 4.5%).
    """
    if serie not in macro.columns:
        raise KeyError(f"La serie '{serie}' no está en el DataFrame macro.")
    valores = macro[serie].dropna()
    if valores.empty:
        raise ValueError(f"La serie '{serie}' no tiene datos en el periodo.")
    return float(valores.mean() / 100)


def tasa_libre_riesgo_diaria(
    macro: pd.DataFrame, indice: pd.DatetimeIndex, serie: str = "DGS3MO"
) -> pd.Series:
    """Tasa libre de riesgo diaria (decimal) alineada a un índice de fechas.

    Convierte la tasa anual en tasa diaria compuesta:
    ``(1 + r_anual) ** (1 / 252) − 1``.
    """
    anual = alinear_macro_a_diario(macro[[serie]], indice)[serie].bfill() / 100
    return ((1 + anual) ** (1 / DIAS_HABILES) - 1).rename("rf_diaria")


def calcular_inflacion_interanual(
    macro: Union[pd.DataFrame, pd.Series], serie: str = "CPIAUCSL"
) -> pd.Series:
    """Inflación interanual (decimal) a partir de un índice de precios mensual."""
    ipc = macro[serie] if isinstance(macro, pd.DataFrame) else macro
    ipc = ipc.dropna()
    return ipc.pct_change(12).dropna().rename("inflacion_interanual")


def deflactar_retorno_anual(retorno_nominal: pd.Series, inflacion_anual: float) -> pd.Series:
    """Convierte retornos anuales nominales en reales (ecuación de Fisher).

    ``r_real = (1 + r_nominal) / (1 + π) − 1``.
    """
    return (1 + retorno_nominal) / (1 + inflacion_anual) - 1
