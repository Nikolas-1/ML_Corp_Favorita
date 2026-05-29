import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo.joblib"
DEMO_PATH = BASE_DIR / "test_features_sample.parquet"

RISK_COLORS = {
    "bajo": "#B8E1D1",
    "medio": "#F7D9A6",
    "alto": "#F4B6C2",
}


st.set_page_config(
    page_title="Prediccion de Demanda",
    page_icon="🛒",
    layout="wide",
)


@st.cache_resource
def load_pipeline():
    pipeline = joblib.load(MODEL_PATH)
    return pipeline


@st.cache_data
def load_demo_data(limit: int = 50) -> pd.DataFrame:
    demo_df = pd.read_parquet(DEMO_PATH)
    demo_df = demo_df.head(limit).copy()
    if "unit_sales" in demo_df.columns:
        demo_df = demo_df.drop(columns=["unit_sales"])
    return demo_df


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(uploaded_file)
    if suffix == ".parquet":
        return pd.read_parquet(uploaded_file)
    raise ValueError("Formato no soportado. Sube un archivo CSV o Parquet.")


def coerce_boolean_like(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series

    normalized = series.astype(str).str.strip().str.lower()
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
        "si": True,
        "sí": True,
    }
    if normalized.isin(mapping.keys()).all():
        return normalized.map(mapping).astype(bool)
    return series


def validate_input_dataframe(
    df: pd.DataFrame,
    feature_columns: list[str],
    include_risk: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    cleaned = df.copy()
    messages: list[str] = []

    required = list(feature_columns)
    if include_risk:
        required.append("current_stock")

    missing = [col for col in required if col not in cleaned.columns]
    if missing:
        raise ValueError(f"Faltan columnas obligatorias: {', '.join(missing)}")

    if "onpromotion" in cleaned.columns:
        cleaned["onpromotion"] = coerce_boolean_like(cleaned["onpromotion"])

    if "oil_price" in cleaned.columns:
        null_count = int(cleaned["oil_price"].isna().sum())
        if null_count:
            messages.append(
                f"Se imputaron {null_count} valores nulos de oil_price con la mediana del pipeline."
            )

    if "current_stock" in cleaned.columns and (cleaned["current_stock"] < 0).any():
        raise ValueError("current_stock no puede contener valores negativos.")

    if "days_remaining" in cleaned.columns:
        invalid_days = cleaned["days_remaining"].notna() & (cleaned["days_remaining"] <= 0)
        if invalid_days.any():
            raise ValueError("days_remaining debe ser mayor que 0 cuando se informe.")

    return cleaned, messages


def run_inference(
    df: pd.DataFrame,
    pipeline: dict,
) -> tuple[pd.DataFrame, list[str]]:
    feature_columns = list(pipeline["feature_columns"])
    cleaned_df, messages = validate_input_dataframe(df, feature_columns)

    model = pipeline["model"]
    oil_median = float(pipeline["oil_median"])
    risk_fn = pipeline["waste_risk_fn"]

    scoring_df = cleaned_df.copy()
    scoring_df["oil_price"] = scoring_df["oil_price"].fillna(oil_median)

    predictions = np.clip(
        np.expm1(model.predict(scoring_df[feature_columns])),
        0,
        None,
    )

    results_df = cleaned_df.copy()
    results_df["predicted_demand"] = predictions
    risk_rows = []
    has_days_remaining = "days_remaining" in results_df.columns
    for _, row in results_df.iterrows():
        risk_result = risk_fn(
            predicted_demand=float(row["predicted_demand"]),
            current_stock=float(row["current_stock"]),
            family_code=int(row["family"]),
            days_remaining=int(row["days_remaining"]) if has_days_remaining and pd.notna(row["days_remaining"]) else None,
        )
        risk_rows.append(
            {
                "family_name": risk_result["family"],
                "risk_level": risk_result["risk_level"],
                "risk_emoji": risk_result["risk_emoji"],
                "dos": risk_result["dos"],
                "stock_demand_ratio": risk_result["stock_demand_ratio"],
                "sellable_units": risk_result["sellable_units"],
                "days_remaining_used": risk_result["days_remaining"],
                "shelf_life_days": risk_result["shelf_life_days"],
                "explanation": risk_result["explanation"],
            }
        )

    results_df = pd.concat([results_df.reset_index(drop=True), pd.DataFrame(risk_rows)], axis=1)

    return results_df, messages


def build_demo_dataframe(base_df: pd.DataFrame, default_stock: float) -> pd.DataFrame:
    demo_df = base_df.copy()
    demo_df["current_stock"] = float(default_stock)
    return demo_df


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="predictions")
    return buffer.getvalue()


def render_summary(results_df: pd.DataFrame, metadata: dict):
    risk_counts = results_df["risk_level"].value_counts()
    high_risk = int(risk_counts.get("alto", 0))
    medium_risk = int(risk_counts.get("medio", 0))
    low_risk = int(risk_counts.get("bajo", 0))
    avg_prediction = float(results_df["predicted_demand"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filas procesadas", len(results_df))
    c2.metric("Demanda promedio", f"{avg_prediction:,.2f}")
    c3.metric("Riesgo alto", high_risk)
    c4.metric("Riesgo medio / bajo", f"{medium_risk} / {low_risk}")

    with st.expander("Metricas del modelo"):
        test_metrics = metadata.get("test_metrics", {})
        st.info(
            "Estas metricas no cambian con el demo ni con el CSV que subes. Son metricas de evaluacion del modelo guardadas dentro de modelo.joblib."
        )
        st.json(
            {
                "model_type": metadata.get("model_type"),
                "best_iteration": metadata.get("best_iteration"),
                "RMSE": test_metrics.get("RMSE"),
                "MAE": test_metrics.get("MAE"),
                "MAPE": test_metrics.get("MAPE"),
                "R2": test_metrics.get("R2"),
            }
        )


def build_risk_summary_table(results_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results_df["risk_level"]
        .value_counts()
        .rename_axis("risk_level")
        .reset_index(name="count")
    )
    summary["pct"] = (summary["count"] / len(results_df) * 100).round(1)
    summary["risk_level"] = pd.Categorical(
        summary["risk_level"],
        categories=["bajo", "medio", "alto"],
        ordered=True,
    )
    summary = summary.sort_values("risk_level").reset_index(drop=True)
    summary["risk_level"] = summary["risk_level"].astype(str)
    return summary


def build_family_risk_table(results_df: pd.DataFrame) -> pd.DataFrame:
    family_table = (
        results_df.groupby(["family_name", "risk_level"])
        .size()
        .unstack(fill_value=0)
    )
    for column in ["bajo", "medio", "alto"]:
        if column not in family_table.columns:
            family_table[column] = 0
    family_table = family_table[["bajo", "medio", "alto"]]
    family_table["total"] = family_table.sum(axis=1)
    family_table["pct_alto"] = (family_table["alto"] / family_table["total"] * 100).round(1)
    return family_table.sort_values(["pct_alto", "total"], ascending=[False, False])


def build_styled_summary(summary: pd.DataFrame) -> pd.DataFrame:
    styled = summary.copy()
    styled["nivel"] = styled["risk_level"].map(
        {
            "bajo": "Bajo",
            "medio": "Medio",
            "alto": "Alto",
        }
    )
    styled["porcentaje"] = styled["pct"].map(lambda value: f"{value:.1f}%")
    return styled[["nivel", "count", "porcentaje"]].rename(columns={"count": "casos"})


def build_styled_family_table(family_table: pd.DataFrame) -> pd.DataFrame:
    styled = family_table.reset_index().rename(columns={"family_name": "familia"})
    styled["pct_alto"] = styled["pct_alto"].map(lambda value: f"{value:.1f}%")
    return styled


def render_risk_badges(summary: pd.DataFrame):
    cards = {
        row["risk_level"]: {"count": int(row["count"]), "pct": float(row["pct"])}
        for _, row in summary.iterrows()
    }
    c1, c2, c3 = st.columns(3)
    for column, risk_level, label in [
        (c1, "bajo", "Riesgo bajo"),
        (c2, "medio", "Riesgo medio"),
        (c3, "alto", "Riesgo alto"),
    ]:
        info = cards.get(risk_level, {"count": 0, "pct": 0.0})
        column.markdown(
            f"""
            <div style="background:{RISK_COLORS[risk_level]}; border-radius:16px; padding:18px 20px; min-height:110px;">
                <div style="font-size:0.95rem; color:#3a3a3a; margin-bottom:8px;"><strong>{label}</strong></div>
                <div style="font-size:2rem; line-height:1; color:#2f2f2f;"><strong>{info["count"]}</strong></div>
                <div style="font-size:0.95rem; color:#4f4f4f; margin-top:8px;">{info["pct"]:.1f}% del total</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def create_overview_chart(summary: pd.DataFrame) -> go.Figure:
    labels = {"bajo": "Bajo", "medio": "Medio", "alto": "Alto"}
    chart_df = summary.copy()
    chart_df["label"] = chart_df["risk_level"].map(labels)
    fig = px.bar(
        chart_df,
        x="label",
        y="count",
        color="risk_level",
        color_discrete_map=RISK_COLORS,
        text="pct",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Nivel de riesgo",
        yaxis_title="Cantidad de registros",
    )
    return fig


def create_family_distribution_chart(family_table: pd.DataFrame) -> go.Figure:
    chart_df = family_table.reset_index()
    fig = go.Figure()
    for column in ["bajo", "medio", "alto"]:
        fig.add_trace(
            go.Bar(
                x=chart_df["family_name"],
                y=chart_df[column],
                name=column.capitalize(),
                marker_color=RISK_COLORS[column],
            )
        )
    fig.update_layout(
        barmode="stack",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Familia",
        yaxis_title="Cantidad de registros",
        legend_title="Riesgo",
    )
    return fig


def create_pct_high_chart(family_table: pd.DataFrame) -> go.Figure:
    chart_df = family_table.reset_index().sort_values("pct_alto", ascending=False)
    fig = px.bar(
        chart_df,
        x="family_name",
        y="pct_alto",
        color_discrete_sequence=["#DAB6FC"],
        text="pct_alto",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Familia",
        yaxis_title="% de casos en riesgo alto",
    )
    return fig


def create_histogram_chart(series: pd.Series, color: str, x_title: str, y_title: str) -> go.Figure:
    fig = px.bar(
        x=series.index.astype(str),
        y=series.values,
        color_discrete_sequence=[color],
    )
    fig.update_layout(
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title=x_title,
        yaxis_title=y_title,
    )
    return fig


def render_analysis(results_df: pd.DataFrame):
    st.subheader("Analisis de riesgo")
    st.caption(
        "Riesgo bajo ocurre cuando el stock actual es menor o igual a lo que se alcanzaria a vender antes del vencimiento."
    )

    summary = build_risk_summary_table(results_df)
    family_table = build_family_risk_table(results_df)
    styled_summary = build_styled_summary(summary)
    styled_family_table = build_styled_family_table(family_table)

    render_risk_badges(summary)

    c1, c2 = st.columns(2)
    with c1:
        st.write("Resumen global")
        st.dataframe(styled_summary, width="stretch", hide_index=True)
        st.plotly_chart(create_overview_chart(summary), width="stretch")
        st.caption("Muestra cuantas filas quedaron en bajo, medio y alto. Sirve para ver si el lote esta balanceado o si predomina el sobrestock.")

    with c2:
        st.write("Distribucion por familia")
        st.dataframe(styled_family_table, width="stretch", hide_index=True)
        st.plotly_chart(create_family_distribution_chart(family_table), width="stretch")
        st.caption("Cada barra representa una familia y se divide por color segun el nivel de riesgo. Ayuda a detectar familias mas expuestas.")

    st.write("% de riesgo alto por familia")
    st.plotly_chart(create_pct_high_chart(family_table), width="stretch")
    st.caption("Compara familias por proporcion de casos criticos. Una familia puede tener pocos casos totales pero aun asi una alta fraccion en rojo.")

    ratio_hist = pd.cut(
        results_df["stock_demand_ratio"],
        bins=[0, 1, 1.5, 2, 3, float("inf")],
        labels=["0-1", "1-1.5", "1.5-2", "2-3", "3+"],
        include_lowest=True,
    ).value_counts().sort_index()

    dos_hist = pd.cut(
        results_df["dos"],
        bins=[0, 1, 3, 7, 14, 30, float("inf")],
        labels=["0-1d", "1-3d", "3-7d", "7-14d", "14-30d", "30d+"],
        include_lowest=True,
    ).value_counts().sort_index()

    c3, c4 = st.columns(2)
    with c3:
        st.write("Distribucion del ratio DoS / vida util")
        st.plotly_chart(
            create_histogram_chart(
                ratio_hist,
                "#C7CEEA",
                "Rango del ratio",
                "Cantidad de registros",
            ),
            width="stretch",
        )
        st.caption("Si el ratio es menor o igual a 1, en principio el inventario se venderia antes de vencer. Entre 1 y 1.5 es alerta media; por encima de 1.5 es alto.")
    with c4:
        st.write("Distribucion de Days of Supply")
        st.plotly_chart(
            create_histogram_chart(
                dos_hist,
                "#A8D8EA",
                "Rango de dias",
                "Cantidad de registros",
            ),
            width="stretch",
        )
        st.caption("Days of Supply indica cuantos dias alcanzaria el stock actual si la demanda se comporta como la predicha por el modelo.")

    low_risk_examples = results_df[results_df["risk_level"] == "bajo"].copy()
    if not low_risk_examples.empty:
        st.write("Ejemplos de riesgo bajo")
        st.dataframe(
            low_risk_examples[
                [
                    "family_name",
                    "predicted_demand",
                    "current_stock",
                    "days_remaining_used",
                    "sellable_units",
                    "dos",
                    "stock_demand_ratio",
                    "explanation",
                ]
            ].head(10),
            width="stretch",
        )
        st.caption("Estos ejemplos muestran casos en los que el stock actual no supera lo que se venderia antes del vencimiento.")


def render_downloads(results_df: pd.DataFrame):
    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    xlsx_bytes = dataframe_to_excel_bytes(results_df)

    d1, d2 = st.columns(2)
    d1.download_button(
        "Descargar resultados CSV",
        data=csv_bytes,
        file_name="predicciones_demanda_riesgo.csv",
        mime="text/csv",
        width='stretch',
    )
    d2.download_button(
        "Descargar resultados Excel",
        data=xlsx_bytes,
        file_name="predicciones_demanda_riesgo.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width='stretch',
    )


def render_input_help(feature_columns: list[str], oil_median: float):
    with st.expander("Formato esperado del archivo"):
        st.markdown(
            """
            Sube un `CSV` o `Parquet` ya featureado para el modelo.

            Columnas obligatorias:
            - 19 features del modelo
            - `current_stock`

            Columna opcional:
            - `days_remaining`
            """
        )
        st.code(", ".join(feature_columns), language="text")
        example_df = pd.DataFrame(
            [
                {
                    "store_nbr": 1,
                    "item_nbr": 105574,
                    "onpromotion": False,
                    "family": 1,
                    "city": 5,
                    "state": 3,
                    "type": 2,
                    "cluster": 7,
                    "holiday_event": 0,
                    "dow": 2,
                    "mes": 3,
                    "semana": 12,
                    "fin_semana": 0,
                    "lag_7": 8.5,
                    "rm_7": 9.1,
                    "rm_28": 8.8,
                    "hist_mean": 9.0,
                    "days_to_next_holiday": 5,
                    "oil_price": oil_median,
                    "current_stock": 50,
                    "days_remaining": 4,
                }
            ]
        )
        st.dataframe(example_df, width='stretch')
        st.caption(
            "El modelo fue entrenado con log1p sobre unit_sales; la app revierte la escala con expm1 antes de mostrar la demanda real."
        )


def main():
    st.title("Prediccion de Demanda y Riesgo de Desperdicio")
    st.write(
        "Demo publica en Streamlit para estimar demanda diaria y clasificar riesgo de desperdicio en productos perecederos."
    )

    pipeline = load_pipeline()
    feature_columns = list(pipeline["feature_columns"])
    model_metadata = pipeline.get("model_metadata", {})
    oil_median = float(pipeline["oil_median"])

    st.sidebar.header("Modo")
    mode = st.sidebar.radio(
        "Selecciona una opcion",
        ["Demo rapida", "Subir archivo"],
    )

    render_input_help(feature_columns, oil_median)

    if mode == "Demo rapida":
        st.subheader("Demo con muestra de test_features_sample.parquet")
        demo_rows = st.sidebar.slider("Filas demo", min_value=5, max_value=100, value=20, step=5)
        demo_stock = st.sidebar.number_input(
            "current_stock para demo",
            min_value=0.0,
            value=50.0,
            step=5.0,
        )
        include_days = st.sidebar.checkbox("Agregar days_remaining", value=False)
        demo_days = None
        if include_days:
            demo_days = st.sidebar.number_input(
                "days_remaining para demo",
                min_value=1,
                value=4,
                step=1,
            )

        demo_df = load_demo_data(limit=demo_rows)
        demo_df = build_demo_dataframe(demo_df, demo_stock)
        if demo_days is not None:
            demo_df["days_remaining"] = int(demo_days)

        st.write("Vista previa del dataset demo")
        st.dataframe(demo_df.head(10), width='stretch')

        if st.button("Ejecutar demo", type="primary"):
            try:
                results_df, messages = run_inference(demo_df, pipeline)
                for message in messages:
                    st.info(message)
                render_summary(results_df, model_metadata)
                render_analysis(results_df)
                st.subheader("Resultados")
                st.dataframe(results_df, width='stretch')
                render_downloads(results_df)
            except Exception as exc:
                st.error(f"No fue posible ejecutar la demo: {exc}")

    else:
        st.subheader("Subir archivo featureado")
        uploaded_file = st.file_uploader(
            "Carga un archivo CSV o Parquet con las features del modelo y current_stock.",
            type=["csv", "parquet"],
        )

        if uploaded_file is not None:
            try:
                input_df = read_uploaded_file(uploaded_file)
                st.write("Vista previa del archivo")
                st.dataframe(input_df.head(10), width='stretch')

                if st.button("Procesar archivo", type="primary"):
                    results_df, messages = run_inference(input_df, pipeline)
                    for message in messages:
                        st.info(message)
                    render_summary(results_df, model_metadata)
                    render_analysis(results_df)
                    st.subheader("Resultados")
                    st.dataframe(results_df, width='stretch')
                    render_downloads(results_df)
            except Exception as exc:
                st.error(f"No fue posible procesar el archivo: {exc}")


if __name__ == "__main__":
    main()
