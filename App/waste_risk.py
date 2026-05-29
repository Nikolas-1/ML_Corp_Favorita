"""
waste_risk.py
=============
Módulo de estimación de riesgo de desperdicio para productos perecederos.
Proyecto: Predicción de demanda - Corporación Favorita
Autor:    David Santiago Ramos Moreno
Curso:    Análisis con Machine Learning — MINE / Uniandes

Fundamento metodológico
-----------------------
El riesgo de desperdicio se estima a partir del indicador Days of Supply (DoS),
métrica estándar en gestión de inventario definida por APQC como:

    DoS = stock_actual / demanda_diaria_predicha          (días de inventario)

Para productos perecederos, el DoS se normaliza contra la vida útil de la familia
con el fin de obtener un indicador adimensional comparable entre categorías:

    ratio = DoS / shelf_life
          = stock_actual / (demanda_diaria_predicha × shelf_life)

Este enfoque es consistente con la literatura de sistemas de revisión periódica
para perecederos con vida útil corta (3-9 días), que usa la fracción de stock
respecto a la demanda acumulada antes del vencimiento como estimador del riesgo
de desperdicio y disponibilidad en estante [1].

Umbrales del semáforo:
    ratio ≤ 1.0          → bajo  (DoS dentro de la vida útil)
    1.0 < ratio ≤ 1.5    → medio (DoS supera levemente la vida útil)
    ratio > 1.5          → alto  (DoS >> vida útil, riesgo claro de caducidad)

Referencias
-----------
[1] Broekmeulen, R.A.C.M., & van Donselaar, K.H. (2025). Easy-to-use estimators
    for waste, on shelf availability and number of orders in a periodic review
    inventory system with perishable items. International Journal of Production
    Economics. https://doi.org/10.1016/j.ijpe.2025.109493

[2] APQC. (2026). Inventory days of supply. Open Standards Benchmarking.
    https://www.apqc.org/resources/benchmarking/open-standards-benchmarking/measures/inventory-days-supply

Uso básico
----------
from waste_risk import classify_waste_risk, classify_batch

# Item individual
resultado = classify_waste_risk(
    predicted_demand = 12.5,   # unidades/día predichas por LightGBM
    current_stock    = 50.0,   # unidades actuales en inventario
    family_code      = 1,      # DAIRY (int 0-8, label encoding alfabético)
    days_remaining   = None    # si None, usa shelf_life de la familia
)
print(resultado['risk_level'])   # 'alto' | 'medio' | 'bajo'
print(resultado['dos'])          # Days of Supply calculado

# Batch sobre DataFrame
import pandas as pd
df = pd.DataFrame({
    'predicted_demand': [12.5, 5.0, 30.0],
    'current_stock'   : [50.0, 6.0, 25.0],
    'family'          : [1, 4, 7],
})
df_risk = classify_batch(df)
"""

from __future__ import annotations
import warnings
from typing import Optional
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Constantes de dominio
# ---------------------------------------------------------------------------

# Mapeo label-encoding → nombre de familia (orden alfabético, sklearn estándar)
FAMILY_MAP: dict[int, str] = {
    0: 'BREAD/BAKERY',
    1: 'DAIRY',
    2: 'DELI',
    3: 'EGGS',
    4: 'MEATS',
    5: 'POULTRY',
    6: 'PREPARED FOODS',
    7: 'PRODUCE',
    8: 'SEAFOOD',
}

# Vida útil estimada en días (refrigeración estándar de supermercado)
# Fuente: FDA Food Safety Guidelines + criterio de cadena de frío Latinoamérica
SHELF_LIFE_DAYS: dict[str, int] = {
    'BREAD/BAKERY'  :  3,
    'DAIRY'         :  7,
    'DELI'          :  3,
    'EGGS'          : 21,
    'MEATS'         :  4,
    'POULTRY'       :  2,
    'PREPARED FOODS':  3,
    'PRODUCE'       :  5,
    'SEAFOOD'       :  2,
}

# Umbrales del semáforo basados en ratio = DoS / shelf_life
RISK_THRESHOLDS = {
    'alto' : 1.5,   # DoS supera 1.5× la vida útil
    'medio': 1.0,   # DoS supera la vida útil
}

# Paleta para visualización (Streamlit / Plotly / Matplotlib)
RISK_COLORS = {'alto': '#E74C3C', 'medio': '#F39C12', 'bajo': '#27AE60'}
RISK_EMOJIS = {'alto': '🔴',      'medio': '🟡',      'bajo': '🟢'}


# ---------------------------------------------------------------------------
# Función principal: item individual
# ---------------------------------------------------------------------------

def classify_waste_risk(
    predicted_demand: float,
    current_stock: float,
    family_code: int,
    days_remaining: Optional[int] = None,
) -> dict:
    """
    Clasifica el riesgo de desperdicio de un producto perecedero.

    Calcula el Days of Supply (DoS) normalizado por la vida útil de la familia:

        DoS   = current_stock / predicted_demand
        ratio = DoS / shelf_life = current_stock / (predicted_demand × shelf_life)

    Parámetros
    ----------
    predicted_demand : float
        Demanda diaria predicha por LightGBM en escala original (post expm1).
    current_stock : float
        Unidades disponibles en inventario.
    family_code : int
        Código de familia 0-8 (label encoding alfabético de sklearn).
    days_remaining : int, opcional
        Días hasta vencimiento del lote. Si None, usa shelf_life de la familia.

    Retorna
    -------
    dict con:
        family, shelf_life_days, days_remaining,
        predicted_demand, current_stock,
        dos             : Days of Supply en días
        sellable_units  : unidades vendibles antes de vencer
        stock_demand_ratio : ratio = DoS / shelf_life
        risk_level      : 'alto' | 'medio' | 'bajo'
        risk_color, risk_emoji, explanation
    """
    family_name = FAMILY_MAP.get(int(family_code), 'UNKNOWN')
    shelf_life  = SHELF_LIFE_DAYS.get(family_name, 5)

    if days_remaining is None:
        days_remaining = shelf_life

    if predicted_demand <= 0:
        warnings.warn(
            f'predicted_demand={predicted_demand:.3f} ≤ 0. '
            'Verificar salida del modelo. Se asigna riesgo ALTO por precaución.'
        )
        dos            = float('inf')
        ratio          = float('inf')
        sellable_units = 0.0
    else:
        dos            = current_stock / predicted_demand
        sellable_units = predicted_demand * days_remaining
        ratio          = dos / days_remaining   # = stock / (demand × shelf_life)

    if ratio > RISK_THRESHOLDS['alto']:
        risk = 'alto'
        explanation = (
            f'DoS={dos:.1f}d supera {ratio:.1f}× la vida útil ({days_remaining}d). '
            f'Stock ({current_stock:.1f} u) excede ampliamente lo vendible '
            f'antes del vencimiento ({sellable_units:.1f} u).'
        )
    elif ratio > RISK_THRESHOLDS['medio']:
        risk = 'medio'
        explanation = (
            f'DoS={dos:.1f}d supera levemente la vida útil ({days_remaining}d). '
            f'Stock ({current_stock:.1f} u) supera la demanda proyectada '
            f'({sellable_units:.1f} u). Monitorear de cerca.'
        )
    else:
        risk = 'bajo'
        explanation = (
            f'DoS={dos:.1f}d dentro de la vida útil ({days_remaining}d). '
            f'Stock ({current_stock:.1f} u) se venderá antes del vencimiento '
            f'({sellable_units:.1f} u proyectadas).'
        )

    return {
        'family'            : family_name,
        'shelf_life_days'   : shelf_life,
        'days_remaining'    : days_remaining,
        'predicted_demand'  : float(predicted_demand),
        'current_stock'     : float(current_stock),
        'dos'               : float(dos),
        'sellable_units'    : float(sellable_units),
        'stock_demand_ratio': float(ratio),
        'risk_level'        : risk,
        'risk_color'        : RISK_COLORS[risk],
        'risk_emoji'        : RISK_EMOJIS[risk],
        'explanation'       : explanation,
    }


# ---------------------------------------------------------------------------
# Función batch: sobre DataFrame
# ---------------------------------------------------------------------------

def classify_batch(
    df: pd.DataFrame,
    demand_col: str = 'predicted_demand',
    stock_col:  str = 'current_stock',
    family_col: str = 'family',
    days_col:   Optional[str] = None,
) -> pd.DataFrame:
    """
    Aplica classify_waste_risk sobre un DataFrame completo.

    Columnas requeridas: demand_col, stock_col, family_col.
    Columna opcional  : days_col (días hasta vencimiento por fila).

    Retorna el DataFrame original con columnas de riesgo añadidas.
    """
    faltantes = [c for c in [demand_col, stock_col, family_col] if c not in df.columns]
    if faltantes:
        raise ValueError(f'Columnas faltantes en el DataFrame: {faltantes}')

    rows = []
    for _, row in df.iterrows():
        days = int(row[days_col]) if days_col and days_col in df.columns else None
        r    = classify_waste_risk(
            predicted_demand = float(row[demand_col]),
            current_stock    = float(row[stock_col]),
            family_code      = int(row[family_col]),
            days_remaining   = days,
        )
        rows.append({k: r[k] for k in [
            'family', 'shelf_life_days', 'days_remaining',
            'dos', 'sellable_units', 'stock_demand_ratio',
            'risk_level', 'risk_color', 'risk_emoji', 'explanation',
        ]})

    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# ---------------------------------------------------------------------------
# Utilidades de resumen
# ---------------------------------------------------------------------------

def risk_summary(df: pd.DataFrame, risk_col: str = 'risk_level') -> pd.DataFrame:
    """Tabla resumen con conteo y porcentaje por nivel de riesgo."""
    counts  = df[risk_col].value_counts()
    pct     = (counts / counts.sum() * 100).round(1)
    summary = pd.DataFrame({'count': counts, 'pct': pct})
    return summary.reindex([r for r in ['alto', 'medio', 'bajo'] if r in summary.index])


def get_shelf_life(family_code: int) -> int:
    """Retorna la vida útil en días para un código de familia."""
    return SHELF_LIFE_DAYS.get(FAMILY_MAP.get(int(family_code), 'UNKNOWN'), 5)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print('=== waste_risk.py — Self-test ===\n')
    print('Fórmula: ratio = DoS / shelf_life = stock / (demand × shelf_life)\n')

    # (demand, stock, family_code, days_remaining, expected_risk)
    # ratio = stock / (demand × shelf_life)
    casos = [
        (10.0, 110.0, 1, None, 'alto'),    # DAIRY   sl=7  DoS=11.0  ratio=1.57 → alto
        (10.0,  50.0, 4, None, 'medio'),   # MEATS   sl=4  DoS=5.0   ratio=1.25 → medio
        (10.0,   5.0, 7, None, 'bajo'),    # PRODUCE sl=5  DoS=0.5   ratio=0.10 → bajo
        (15.0, 100.0, 8, None, 'alto'),    # SEAFOOD sl=2  DoS=6.7   ratio=3.33 → alto
        ( 5.0,   8.0, 0,    2, 'bajo'),    # BREAD   sl=3  DoS=1.6   ratio=0.80 → bajo
    ]

    errores = 0
    print(f'{"Familia":<20} {"DoS":>5}  {"ratio":>6}  {"resultado":>8}  {"esperado":>8}')
    print('─' * 60)
    for d, s, fc, dr, esperado in casos:
        r  = classify_waste_risk(d, s, fc, dr)
        ok = r['risk_level'] == esperado
        if not ok:
            errores += 1
        print(f'{"✓" if ok else "✗"} {r["family"]:<20} '
              f'{r["dos"]:>5.1f}  {r["stock_demand_ratio"]:>6.2f}  '
              f'{r["risk_level"]:>8}  {esperado:>8}')

    print('─' * 60)
    assert errores == 0, f'{errores} test(s) fallaron'
    print('Todos los tests OK ✓')
