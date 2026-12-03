# Análisis de Activos Financieros

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![pandas](https://img.shields.io/badge/pandas-2.2.1-150458)
![yfinance](https://img.shields.io/badge/yfinance-1.8.0-1f77b4)
![Streamlit](https://img.shields.io/badge/streamlit-1.68-FF4B4B)
![License](https://img.shields.io/badge/license-MIT-green)

Proyecto de análisis cuantitativo de activos financieros que descarga precios históricos de mercado, calcula métricas clave de rendimiento y riesgo (retornos, volatilidad, drawdown, Sharpe, VaR y CVaR), optimiza portafolios con la frontera eficiente de Markowitz, valida las estrategias fuera de muestra con backtesting walk-forward y pruebas de significancia, incorpora tasas e inflación desde FRED y publica los resultados en un dashboard de Streamlit y un modelo de datos para Power BI.

## Objetivos

- Construir un flujo reproducible de descarga, limpieza y persistencia de precios históricos.
- Implementar un módulo de métricas financieras documentado y cubierto por pruebas unitarias.
- Comparar activos de distinta naturaleza (acciones, ETFs, oro, criptomonedas) bajo un marco común.
- Producir visualizaciones estáticas y dashboards interactivos para análisis exploratorio.
- Construir portafolios óptimos (máximo Sharpe, mínima volatilidad) y la frontera eficiente.
- Evaluar estrategias simples con backtesting libre de sesgo de anticipación y con costos.
- Medir el desempeño frente a la tasa libre de riesgo observada y la inflación (FRED).
- Publicar resultados en un dashboard interactivo (Streamlit) y en Power BI.
- Establecer una base reutilizable de código `src/` para los siguientes proyectos del portafolio.

## Estructura del proyecto

```
financial-asset-analysis/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_descarga_datos.ipynb
│   ├── 02_analisis_retornos.ipynb
│   ├── 03_riesgo_volatilidad.ipynb
│   ├── 04_visualizaciones.ipynb
│   ├── 05_cvar_markowitz.ipynb
│   ├── 06_backtesting.ipynb
│   ├── 07_walk_forward.ipynb
│   └── 08_macro_fred_powerbi.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # descarga (yfinance) y persistencia
│   ├── metrics.py          # retornos, volatilidad, drawdown, Sharpe, VaR, CVaR
│   ├── portfolio.py        # Markowitz, Ledoit-Wolf, paridad de riesgo, frontera
│   ├── backtesting.py      # medias móviles, rebalanceo, walk-forward, bootstrap
│   ├── macro_data.py       # series FRED, tasa libre de riesgo, inflación
│   ├── export_powerbi.py   # modelo estrella en CSV
│   └── visualizer.py
├── app/
│   └── dashboard.py        # dashboard Streamlit
├── powerbi/
│   ├── README.md           # modelo, relaciones y medidas DAX
│   └── data/
├── reports/
│   └── figures/
├── tests/
│   ├── test_metrics.py
│   ├── test_extensiones.py
│   └── test_walk_forward.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Activos analizados

Portafolio diversificado entre clases de activos globales y locales colombianos.

| Ticker     | Nombre                              | Tipo                       |
|------------|-------------------------------------|----------------------------|
| AAPL       | Apple Inc.                          | Acción (tecnología)        |
| MSFT       | Microsoft Corp.                     | Acción (tecnología)        |
| SPY        | SPDR S&P 500 ETF Trust              | ETF de índice (EE.UU.)     |
| GLD        | SPDR Gold Shares                    | ETF de oro                 |
| BTC-USD    | Bitcoin                             | Criptomoneda               |
| USDCOP=X   | Tasa de cambio USD / COP            | Divisa                     |
| EURUSD=X   | Tasa de cambio EUR / USD            | Divisa                     |
| ICOLCAP.CL | iShares MSCI COLCAP (réplica del índice COLCAP) | ETF de índice local (Colombia) |
| KC=F       | Café Arabica — futuros              | Commodity (exportador)     |

## Instalación

```bash
git clone https://github.com/JoseRomo16/financial-asset-analysis.git
cd financial-asset-analysis

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Uso rápido

```python
from src.data_loader import descargar_precios, TICKERS_DEFAULT
from src.metrics import resumen_metricas, calcular_retornos
from src.visualizer import graficar_retorno_acumulado

# Usa el portafolio diversificado por defecto (acciones, ETFs, oro, cripto,
# divisas, COLCAP y café). También puedes pasar tu propia lista de tickers.
precios = descargar_precios(
    tickers=TICKERS_DEFAULT,
    inicio="2015-01-01",
    fin="2026-11-30",
    guardar=True,
)

retornos = calcular_retornos(precios, metodo="aritmetico")
resumen = resumen_metricas(retornos, tasa_libre_riesgo=0.05)
print(resumen)

graficar_retorno_acumulado((1 + retornos).cumprod(), guardar=True)
```

> Yahoo Finance dejó de publicar el índice `^COLCAP`; se usa el ETF `ICOLCAP.CL`, que lo replica y cotiza en la Bolsa de Valores de Colombia.

## Métricas implementadas

| Métrica                  | Descripción                                                                 |
|--------------------------|------------------------------------------------------------------------------|
| Retorno diario           | Variación porcentual día a día (aritmético o logarítmico).                  |
| Retorno acumulado        | Producto acumulado de (1 + retornos) — crecimiento de 1 unidad invertida.   |
| Volatilidad anualizada   | Desviación estándar de retornos × √252.                                     |
| Drawdown máximo          | Mayor caída desde un máximo histórico hasta el siguiente mínimo.            |
| Ratio de Sharpe          | (Retorno anualizado − tasa libre de riesgo) / volatilidad anualizada.       |
| VaR 95%                  | Pérdida diaria máxima esperada con 95% de confianza (histórico).            |
| CVaR 95%                 | Pérdida media en los días peores que el VaR (Expected Shortfall).           |

## Optimización de portafolio (Markowitz)

`src/portfolio.py` estima μ y Σ anualizados y resuelve con `scipy.optimize` (SLSQP), con pesos *long-only* y un tope opcional por activo:

```python
from src.portfolio import optimizar_max_sharpe, calcular_frontera_eficiente, simular_portafolios

pesos = optimizar_max_sharpe(retornos, tasa_libre_riesgo=0.03, peso_max=0.25)
frontera = calcular_frontera_eficiente(retornos, n_puntos=40)
nube = simular_portafolios(retornos, n_portafolios=10_000)
```

## Backtesting

`src/backtesting.py` ejecuta la señal del día *t* en *t + 1* (sin *look-ahead*) y cobra costos sobre la rotación:

- **Cruce de medias móviles** (`backtest_cruce_medias`): largo/liquidez según SMA corta vs. larga.
- **Rebalanceo periódico** (`backtest_rebalanceo`): nunca, anual, trimestral o mensual hacia pesos objetivo.
- Fuera del mercado, la liquidez rinde el T-Bill a 3 meses vigente cada día (FRED), no 0%.

## Validación walk-forward

Optimizar con todo el historial y luego "probar" sobre ese mismo historial es sesgo de anticipación. `backtest_walk_forward` reestima los pesos en cada rebalanceo **solo con la ventana de datos previa** y opera al día siguiente con costos. Para reducir el error de estimación:

- **Ledoit-Wolf** (`covarianza_ledoit_wolf`): contrae las correlaciones hacia la identidad con intensidad óptima, sin alterar las varianzas.
- **Contracción de μ** hacia la media de los activos y **tope por activo**.
- **Paridad de riesgo** (`optimizar_paridad_riesgo`): no necesita retornos esperados.
- **Tasa libre de riesgo vigente** en cada fecha, sin mirar tasas futuras.
- **Bootstrap circular por bloques** (`bootstrap_diferencia_sharpe`): intervalo de confianza y p-valor para la diferencia de Sharpe entre dos estrategias.

```python
from src.portfolio import crear_estimador_pesos
from src.backtesting import backtest_walk_forward, bootstrap_diferencia_sharpe

estimador = crear_estimador_pesos("max_sharpe", tasa_libre_riesgo=tbill, peso_max=0.25,
                                  cov_estimador="ledoit_wolf", contraccion_mu=0.5)
resultado, pesos = backtest_walk_forward(precios, estimador, ventana=504, frecuencia="trimestral")
```

El notebook 07 compara cinco estrategias fuera de muestra (2016–2026), mide cuánto exageraba el backtest in-sample, analiza la sensibilidad a la ventana y a la frecuencia, y prueba la significancia estadística de las diferencias.

## Datos macro (FRED)

`src/macro_data.py` descarga del CSV público de FRED, sin API key: T-Bill 3M (`DGS3MO`), Tesoro 10 años (`DGS10`), fondos federales (`FEDFUNDS`), IPC (`CPIAUCSL`) y VIX (`VIXCLS`). Con ellos se calcula el Sharpe con la tasa libre de riesgo observada y los retornos reales (ecuación de Fisher).

## Dashboard interactivo (Streamlit)

```bash
streamlit run app/dashboard.py
```

Pestañas: resumen de métricas, precios y correlaciones, riesgo (volatilidad y drawdown), frontera eficiente con pesos óptimos, backtesting (con walk-forward configurable y prueba de significancia) y contexto macro. Los activos, el periodo, la tasa libre de riesgo y el tope por activo se eligen en la barra lateral.

## Power BI

El notebook 08 exporta un modelo estrella (`dim_activo`, `dim_fecha`, `fact_precios`, `fact_metricas`, `fact_pesos`, `fact_frontera`, `fact_backtest`, `fact_pesos_historicos`, `fact_macro`) a `powerbi/data/`. La guía de carga, las relaciones y las medidas DAX están en [`powerbi/README.md`](powerbi/README.md).

## Pruebas

```bash
pytest tests -v
```

53 pruebas: métricas, CVaR, optimización (pesos válidos, el óptimo supera a la simulación), Ledoit-Wolf y paridad de riesgo, backtesting y walk-forward (incluida una prueba de que alterar los precios futuros no cambia ningún resultado pasado), bootstrap, FRED con descarga simulada (sin red) y exportación a Power BI.

## Aprendizajes clave

- Diferencia práctica entre retornos aritméticos y logarítmicos al agregar series temporales.
- Importancia de la anualización (`× 252`, `× √252`) para comparar activos de distinta frecuencia.
- Limitaciones del VaR histórico frente a colas gruesas y cambios de régimen.
- Utilidad del drawdown como medida de riesgo psicológico complementaria a la volatilidad.
- Beneficios de diversificar entre clases de activos correlacionados negativamente.
- El CVaR captura la severidad de la cola que el VaR ignora; es subaditivo y por eso más útil para portafolios.
- Los pesos de máximo Sharpe son muy sensibles al periodo de estimación: un tope por activo reduce la concentración con poco costo en Sharpe.
- Un backtest honesto ejecuta las señales con un día de rezago y descuenta costos de transacción.
- La tasa libre de riesgo cambió de ~0% a ~5% entre 2020 y 2023: usar una tasa fija distorsiona el Sharpe.
- Un backtest in-sample de Markowitz exagera mucho el desempeño; fuera de muestra, la versión ingenua es la que más sufre y los estimadores robustos (Ledoit-Wolf, contracción de μ, topes) recuperan buena parte de la diferencia.
- Los pesos iguales y la paridad de riesgo son referencias difíciles de superar: no estiman retornos esperados, así que no acumulan su error.

## Próximos pasos

- [x] Incorporar Conditional VaR (CVaR / Expected Shortfall).
- [x] Optimización de portafolio mediante frontera eficiente de Markowitz.
- [x] Backtesting de estrategias simples (medias móviles, rebalanceo periódico).
- [x] Integración con datos macroeconómicos (tasas, inflación) desde FRED.
- [x] Dashboard interactivo en Streamlit.
- [x] Modelo de datos y guía para Power BI.
- [x] Backtesting *walk-forward* con estimadores robustos y prueba de significancia.
- [ ] Medir los retornos en pesos colombianos (conversión con USD/COP) para un inversionista local.
- [ ] Incluir el carry de las divisas para poder tratarlas como activos invertibles.
- [ ] Publicar el dashboard en Streamlit Community Cloud.
- [ ] Construir y publicar el `.pbix` en Power BI Service.

## Autor

**Jose Luis Romo Melo** — Economista | Data Scientist en formación

---

*Proyecto 1 de 8 — Portafolio de Data Science Financiero*
