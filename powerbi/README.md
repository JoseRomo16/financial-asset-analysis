# Dashboard en Power BI

Este proyecto genera un **modelo estrella en CSV** listo para Power BI. El archivo `.pbix` se construye en Power BI Desktop siguiendo esta guía (Power BI es una aplicación de escritorio y su formato binario no se genera desde Python).

## 1. Generar los datos

```bash
# Ejecuta los notebooks 01 → 08 en orden (el 08 exporta las tablas):
jupyter nbconvert --to notebook --execute --inplace notebooks/08_macro_fred_powerbi.ipynb
```

`exportar_modelo_powerbi()` (en `src/export_powerbi.py`) escribe en `powerbi/data/`:

| Tabla           | Grano                       | Columnas principales                                                   |
|-----------------|-----------------------------|------------------------------------------------------------------------|
| `dim_activo`    | 1 fila por ticker           | ticker, nombre, tipo, region                                           |
| `dim_fecha`     | 1 fila por día calendario   | fecha, anio, trimestre, mes, nombre_mes, dia_semana, es_habil          |
| `fact_precios`  | ticker × fecha              | precio, retorno, retorno_acumulado, drawdown, volatilidad_21d          |
| `fact_metricas` | 1 fila por ticker           | retorno_total, retorno_anualizado, volatilidad, max_drawdown, sharpe, var_95, cvar_95 |
| `fact_pesos`    | ticker × portafolio         | portafolio, peso                                                       |
| `fact_frontera` | 1 fila por punto            | punto, retorno, volatilidad, peso por ticker                           |
| `fact_backtest` | estrategia × fecha          | estrategia, valor (base 1); las de walk-forward llevan el prefijo `WF \|` |
| `fact_pesos_historicos` | estrategia × fecha × ticker | estrategia, fecha (rebalanceo), ticker, peso                    |
| `fact_macro`    | serie × fecha               | serie (DGS3MO, DGS10, FEDFUNDS, CPIAUCSL, VIXCLS), valor               |

## 2. Cargar en Power BI Desktop

1. **Obtener datos → Texto/CSV** y carga cada archivo de `powerbi/data/`. Mejor aún: **Obtener datos → Carpeta**, apuntando a `powerbi/data/`, para refrescar todo de una vez cuando vuelvas a correr los notebooks.
2. En Power Query revisa los tipos: `fecha` → *Fecha*; métricas → *Número decimal*; `es_habil` → *Verdadero/Falso*. La configuración regional debe interpretar el punto como separador decimal (Archivo → Opciones → Configuración regional → *Inglés (Estados Unidos)* para esta importación).
3. Marca `dim_fecha` como **tabla de fechas** (columna `fecha`).

## 3. Relaciones (vista de modelo)

| Desde (muchos)           | Hacia (uno)          | Cardinalidad |
|--------------------------|----------------------|--------------|
| `fact_precios[ticker]`   | `dim_activo[ticker]` | * → 1        |
| `fact_metricas[ticker]`  | `dim_activo[ticker]` | 1 → 1        |
| `fact_pesos[ticker]`     | `dim_activo[ticker]` | * → 1        |
| `fact_pesos_historicos[ticker]` | `dim_activo[ticker]` | * → 1 |
| `fact_precios[fecha]`    | `dim_fecha[fecha]`   | * → 1        |
| `fact_backtest[fecha]`   | `dim_fecha[fecha]`   | * → 1        |
| `fact_macro[fecha]`      | `dim_fecha[fecha]`   | * → 1        |

Dirección de filtro: única (de la dimensión hacia el hecho).

## 4. Medidas DAX sugeridas

```dax
Precio último =
VAR UltimaFecha = MAX ( fact_precios[fecha] )
RETURN CALCULATE ( MAX ( fact_precios[precio] ), fact_precios[fecha] = UltimaFecha )

Retorno del periodo =
VAR Inicio = CALCULATE ( MIN ( fact_precios[fecha] ), NOT ISBLANK ( fact_precios[retorno] ) )
VAR Fin = MAX ( fact_precios[fecha] )
VAR PrecioInicio = CALCULATE ( MAX ( fact_precios[precio] ), fact_precios[fecha] = Inicio )
VAR PrecioFin = CALCULATE ( MAX ( fact_precios[precio] ), fact_precios[fecha] = Fin )
RETURN DIVIDE ( PrecioFin, PrecioInicio ) - 1

Volatilidad anualizada =
STDEV.S ( fact_precios[retorno] ) * SQRT ( 252 )

Drawdown máximo =
MIN ( fact_precios[drawdown] )

VaR 95% (histórico) =
- PERCENTILEX.INC ( FILTER ( fact_precios, NOT ISBLANK ( fact_precios[retorno] ) ), fact_precios[retorno], 0.05 )

CVaR 95% (histórico) =
VAR Umbral = - [VaR 95% (histórico)]
RETURN - AVERAGEX ( FILTER ( fact_precios, fact_precios[retorno] <= Umbral ), fact_precios[retorno] )

Tasa libre de riesgo promedio =
DIVIDE ( CALCULATE ( AVERAGE ( fact_macro[valor] ), fact_macro[serie] = "DGS3MO" ), 100 )

Sharpe (rf FRED) =
VAR RetAnual = ( 1 + [Retorno del periodo] ) ^ DIVIDE ( 252, COUNTROWS ( FILTER ( fact_precios, NOT ISBLANK ( fact_precios[retorno] ) ) ) / DISTINCTCOUNT ( fact_precios[ticker] ) ) - 1
RETURN DIVIDE ( RetAnual - [Tasa libre de riesgo promedio], [Volatilidad anualizada] )

Valor estrategia =
VAR UltimaFecha = MAX ( fact_backtest[fecha] )
RETURN CALCULATE ( MAX ( fact_backtest[valor] ), fact_backtest[fecha] = UltimaFecha )
```

> Las medidas de retorno, volatilidad, VaR y Sharpe están pensadas para evaluarse **con un solo activo en contexto** (segmentador o eje por `dim_activo[ticker]`). Para comparar todos los activos de un vistazo, usa directamente `fact_metricas`, calculada en Python con la misma metodología que el resto del proyecto.

## 5. Páginas propuestas

1. **Resumen**: tarjetas (retorno, volatilidad, Sharpe, CVaR) + tabla de `fact_metricas` con formato condicional + segmentadores de `tipo` y `region`.
2. **Precios y riesgo**: líneas de `retorno_acumulado` por ticker; área de `drawdown`; línea de `volatilidad_21d`. Segmentador de fechas en `dim_fecha`.
3. **Portafolio**: dispersión de `fact_frontera` (X = volatilidad, Y = retorno); barras apiladas de `fact_pesos` por portafolio.
4. **Backtesting y walk-forward**: líneas de `fact_backtest[valor]` por `estrategia` (segmentador para comparar in-sample vs. `WF |`); área apilada al 100% de `fact_pesos_historicos[peso]` por `ticker`, con segmentador de estrategia.
5. **Macro**: líneas de `fact_macro` filtradas por serie (T-Bill, 10 años, VIX) junto con el drawdown de SPY.

Paleta del proyecto: `#2563EB`, `#16A34A`, `#DC2626`, `#D97706`, `#7C3AED`.
