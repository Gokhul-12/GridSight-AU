from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="GridSight AU", page_icon="⚡", layout="wide")
st.title("GridSight AU")
st.caption("NEM demand forecasting and wholesale price-risk intelligence")

mode = st.sidebar.radio("Data source", ["Certified backtest", "Synthetic demo"])
if mode == "Certified backtest":
    root = Path(st.sidebar.text_input("Model run directory", value="artifacts/vic1-2025-v1"))
    task = st.sidebar.radio("Model", ["demand", "price-risk"])
    metrics_path = root / task / "metrics.json"
    predictions_path = root / task / "predictions.csv"
    if not metrics_path.is_file() or not predictions_path.is_file():
        st.info("Train the certified models using the README, or select Synthetic demo.")
        st.stop()
    metrics = json.loads(metrics_path.read_text())
    if metrics.get("model_version") != "certified-backtest-v1" or metrics.get("task") != task:
        st.error("Select a certified run directory for this model.")
        st.stop()
    predictions = pd.read_csv(predictions_path)
    predictions["AEMO market time"] = pd.to_datetime(
        predictions["interval_end_aemo"]
    ).dt.tz_localize(None)
    st.subheader("Demand forecast" if task == "demand" else "Wholesale price-spike risk")
    split = metrics["splits"]["test"]
    st.caption(
        f'{metrics["region"]} · {metrics["horizon_minutes"]}-minute horizon · '
        f'Holdout {split["first_endpoint_aemo"]} to {split["last_endpoint_aemo"]} (UTC+10)'
    )
    cols = st.columns(3)
    if task == "demand":
        cols[0].metric("Demand MAE", f'{metrics["mae_mw"]:.1f} MW')
        cols[1].metric("Previous-reading MAE", f'{metrics["persistence_mae_mw"]:.1f} MW')
        cols[2].metric("Prediction interval coverage", f'{metrics["empirical_90_interval_coverage"]:.1%}')
        chart_columns = ["actual_mw", "predicted_mw", "lower_mw", "upper_mw"]
    else:
        cols[0].metric("Average precision", f'{metrics["average_precision"]:.3f}')
        cols[1].metric("Alert precision", f'{metrics["precision"]:.1%}')
        cols[2].metric("Spike recall", f'{metrics["recall"]:.1%}')
        st.caption(
            f'{metrics["test_spikes"]} test spikes at or above '
            f'${metrics["spike_threshold_aud_mwh"]:,.0f}/MWh · {metrics["alerts"]} model alerts'
        )
        chart_columns = ["spike_probability"]
    rows = st.select_slider(
        "Recent holdout intervals", options=[min(96, len(predictions)), len(predictions)]
        if len(predictions) > 96 else [len(predictions)],
    )
    st.line_chart(predictions.tail(rows).set_index("AEMO market time")[chart_columns])
    with st.expander("Dataset provenance"):
        st.json({key: metrics[key] for key in ("dataset_version", "export_id", "quality_run_id")})
    st.stop()

st.info("Synthetic data for demonstrating the dashboard.")
artifact_dir = Path(st.sidebar.text_input("Demo artifact directory", value="artifacts/demo"))
metrics_path = artifact_dir / "metrics.json"
predictions_path = artifact_dir / "predictions.csv"

if not metrics_path.exists() or not predictions_path.exists():
    st.info("Generate demo data and train the models first. See the README quick start.")
    st.stop()

metrics = json.loads(metrics_path.read_text())
predictions = pd.read_csv(predictions_path, parse_dates=["timestamp"])

st.warning("Decision-support prototype only — not for trading or power-system operation.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Region", metrics["region"])
c2.metric("Demand MAE", f'{metrics["demand_mae_mw"]:,.0f} MW')
c3.metric("Demand MAPE", f'{metrics["demand_mape_pct"]:.2f}%')
c4.metric("90% band coverage", f'{metrics["interval_coverage_pct"]:.1f}%')

display_rows = st.slider("Intervals to display", 96, min(1_000, len(predictions)), 336)
view = predictions.tail(display_rows)
figure = go.Figure()
figure.add_trace(
    go.Scatter(
        x=pd.concat([view["timestamp"], view["timestamp"].iloc[::-1]]),
        y=pd.concat([view["demand_upper_90_mw"], view["demand_lower_90_mw"].iloc[::-1]]),
        fill="toself",
        fillcolor="rgba(31,119,180,0.15)",
        line={"color": "rgba(255,255,255,0)"},
        name="Empirical 90% band",
    )
)
figure.add_trace(go.Scatter(x=view["timestamp"], y=view["demand_mw"], name="Actual demand"))
figure.add_trace(
    go.Scatter(x=view["timestamp"], y=view["demand_prediction_mw"], name="Forecast")
)
figure.update_layout(yaxis_title="MW", xaxis_title=None, hovermode="x unified")
st.plotly_chart(figure)

st.subheader("Wholesale price-spike risk")
st.caption(
    f'Event definition: regional reference price ≥ ${metrics["spike_threshold_aud_mwh"]:,.0f}/MWh'
)
r1, r2, r3 = st.columns(3)
r1.metric("Test spike events", metrics["spike_events_test"])
r2.metric("Spike precision", f'{metrics["spike_precision"]:.2f}')
r3.metric("Spike recall", f'{metrics["spike_recall"]:.2f}')
st.line_chart(view.set_index("timestamp")["price_spike_probability"], height=250)

with st.expander("Method and limitations"):
    st.markdown(
        """
        The backtest uses chronological train, calibration, and test partitions. Forecast features
        use only lagged demand and price observations plus calendar cycles. Each test prediction is
        one-step-ahead; it is not a recursive seven-day forecast. The prediction band uses held-out
        calibration residuals and remains a baseline rather than a guaranteed interval.
        """
    )

