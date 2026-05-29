import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo.joblib"
DEMO_PATH = BASE_DIR / "test_features.parquet"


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
        st.write(
            {
                "model_type": metadata.get("model_type"),
                "best_iteration": metadata.get("best_iteration"),
                "RMSE": test_metrics.get("RMSE"),
                "MAE": test_metrics.get("MAE"),
                "MAPE": test_metrics.get("MAPE"),
                "R2": test_metrics.get("R2"),
            }
        )


def render_downloads(results_df: pd.DataFrame):
    csv_bytes = results_df.to_csv(index=False).encode("utf-8")
    xlsx_bytes = dataframe_to_excel_bytes(results_df)

    d1, d2 = st.columns(2)
    d1.download_button(
        "Descargar resultados CSV",
        data=csv_bytes,
        file_name="predicciones_demanda_riesgo.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Descargar resultados Excel",
        data=xlsx_bytes,
        file_name="predicciones_demanda_riesgo.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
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
        st.dataframe(example_df, use_container_width=True)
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
        st.subheader("Demo con muestra de test_features.parquet")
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
        st.dataframe(demo_df.head(10), use_container_width=True)

        if st.button("Ejecutar demo", type="primary"):
            try:
                results_df, messages = run_inference(demo_df, pipeline)
                for message in messages:
                    st.info(message)
                render_summary(results_df, model_metadata)
                st.subheader("Resultados")
                st.dataframe(results_df, use_container_width=True)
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
                st.dataframe(input_df.head(10), use_container_width=True)

                if st.button("Procesar archivo", type="primary"):
                    results_df, messages = run_inference(input_df, pipeline)
                    for message in messages:
                        st.info(message)
                    render_summary(results_df, model_metadata)
                    st.subheader("Resultados")
                    st.dataframe(results_df, use_container_width=True)
                    render_downloads(results_df)
            except Exception as exc:
                st.error(f"No fue posible procesar el archivo: {exc}")


if __name__ == "__main__":
    main()
