# utils.py

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# ---------------------------------------------------
# HEATMAP
# ---------------------------------------------------

def plot_heatmap(results):

    data = []

    for pid in results:

        product = results[pid]["test"]["product_name"].iloc[0]

        for model in results[pid]["results"]:

            metrics = results[pid]["results"][model]["metrics"]

            data.append({
                "Product": product,
                "Model": model,
                "MAPE": metrics["MAPE"]
            })

    df = pd.DataFrame(data)

    fig = px.density_heatmap(
        df,
        x="Model",
        y="Product",
        z="MAPE",
        title="MAPE Heatmap"
    )

    fig.update_layout(
        template="plotly_dark",
        height=600
    )

    return fig


# ---------------------------------------------------
# FORECAST CHART
# ---------------------------------------------------

def plot_forecasts(test, preds, model_name):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=test["date"],
            y=test["sales_quantity"],
            mode="lines",
            name="Actual"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=test["date"],
            y=preds,
            mode="lines",
            name="Forecast"
        )
    )

    fig.update_layout(
        title=f"{model_name} Forecast",
        template="plotly_dark",
        xaxis_title="Date",
        yaxis_title="Sales Quantity",
        height=500
    )

    return fig


# ---------------------------------------------------
# DECOMPOSITION CHART
# ---------------------------------------------------

def plot_decomposition(test, model_name):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=test["date"],
            y=test["sales_quantity"].rolling(7).mean(),
            mode="lines",
            name="Trend"
        )
    )

    fig.update_layout(
        title=f"{model_name} Trend Decomposition",
        template="plotly_dark",
        xaxis_title="Date",
        yaxis_title="Trend",
        height=400
    )

    return fig


# ---------------------------------------------------
# MODEL COMPARISON
# ---------------------------------------------------

def plot_model_comparison(metrics_dict):

    models = []
    mapes = []

    for model in metrics_dict:

        models.append(model)

        mapes.append(
            metrics_dict[model]["MAPE"]
        )

    fig = px.bar(
        x=models,
        y=mapes,
        labels={
            "x": "Model",
            "y": "MAPE"
        },
        title="Model Comparison"
    )

    fig.update_layout(
        template="plotly_dark",
        height=500
    )

    return fig


# ---------------------------------------------------
# RADAR CHART
# ---------------------------------------------------

def plot_radar_chart(metrics_dict):

    fig = go.Figure()

    for model in metrics_dict:

        metrics = metrics_dict[model]

        fig.add_trace(
            go.Scatterpolar(
                r=[
                    metrics["MAPE"],
                    metrics["RMSE"],
                    metrics["MAE"],
                    metrics["MASE"]
                ],
                theta=[
                    "MAPE",
                    "RMSE",
                    "MAE",
                    "MASE"
                ],
                fill='toself',
                name=model
            )
        )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True
            )
        ),
        template="plotly_dark",
        title="Radar Comparison",
        height=600
    )

    return fig