import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional


def create_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
    top_n: int = 15,
    nbins: int = 30,
    title: Optional[str] = None,
) -> go.Figure:
    """
    Create an interactive Plotly chart dynamically based on user selections.
    Supported chart_type values:
      - 'Histogram'
      - 'Bar Chart'
      - 'Pie Chart'
      - 'Box Plot'
      - 'Scatter Plot'
      - 'Line Chart'
      - 'Correlation Heatmap'
    """
    if chart_type == "Histogram":
        if not x_col:
            raise ValueError("Please select a column for the Histogram.")
        fig = px.histogram(
            df,
            x=x_col,
            color=color_col,
            nbins=nbins,
            title=title or f"Distribution of {x_col}",
            template="plotly_white",
        )

    elif chart_type == "Bar Chart":
        if not x_col:
            raise ValueError("Please select an X column for the Bar Chart.")
        if y_col:
            # Aggregated bar chart (mean of y_col by x_col)
            agg_df = (
                df.groupby(x_col, dropna=True, observed=False)[y_col]
                .mean()
                .sort_values(ascending=False)
                .head(top_n)
                .reset_index()
            )
            fig = px.bar(
                agg_df,
                x=x_col,
                y=y_col,
                title=title or f"Average {y_col} by {x_col} (Top {top_n})",
                template="plotly_white",
            )
        else:
            counts = df[x_col].value_counts(dropna=True).head(top_n).reset_index()
            counts.columns = [x_col, "Count"]
            fig = px.bar(
                counts,
                x=x_col,
                y="Count",
                title=title or f"Top {top_n} Values in {x_col}",
                template="plotly_white",
            )
        fig.update_layout(xaxis_tickangle=-35)

    elif chart_type == "Pie Chart":
        if not x_col:
            raise ValueError("Please select a column for the Pie Chart.")
        counts = df[x_col].value_counts(dropna=True).head(top_n).reset_index()
        counts.columns = [x_col, "Count"]
        fig = px.pie(
            counts,
            names=x_col,
            values="Count",
            title=title or f"Proportion of {x_col} (Top {top_n})",
            hole=0.3,
        )

    elif chart_type == "Box Plot":
        if not y_col:
            raise ValueError("Please select a numeric Y column for the Box Plot.")
        fig = px.box(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            title=title or (f"{y_col} by {x_col}" if x_col else f"Box Plot of {y_col}"),
            template="plotly_white",
        )
        if x_col:
            fig.update_layout(xaxis_tickangle=-35)

    elif chart_type == "Scatter Plot":
        if not x_col or not y_col:
            raise ValueError("Please select both X and Y columns for the Scatter Plot.")
        sample_df = df.sample(n=min(len(df), 3000), random_state=42) if len(df) > 3000 else df
        fig = px.scatter(
            sample_df,
            x=x_col,
            y=y_col,
            color=color_col,
            opacity=0.65,
            title=title or f"{y_col} vs {x_col}",
            template="plotly_white",
        )

    elif chart_type == "Line Chart":
        if not x_col or not y_col:
            raise ValueError("Please select both X and Y columns for the Line Chart.")
        line_df = df[[x_col, y_col]].dropna().sort_values(by=x_col)
        if len(line_df) > 2000:
            line_df = line_df.groupby(x_col, as_index=False)[y_col].mean()
        fig = px.line(
            line_df,
            x=x_col,
            y=y_col,
            title=title or f"{y_col} over {x_col}",
            template="plotly_white",
        )

    elif chart_type == "Correlation Heatmap":
        num_df = df.select_dtypes(include=["number"])
        if num_df.shape[1] < 2:
            raise ValueError("At least two numeric columns are required for a Correlation Heatmap.")
        corr = num_df.corr().round(2)
        fig = px.imshow(
            corr,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title=title or "Correlation Heatmap",
        )

    else:
        raise ValueError(f"Unsupported chart type: {chart_type}")

    fig.update_layout(margin=dict(l=40, r=40, t=60, b=40))
    return fig


def chart_to_html_bytes(fig: go.Figure) -> bytes:
    """Export a Plotly figure as standalone interactive HTML bytes."""
    return fig.to_html(include_plotlyjs="cdn").encode("utf-8")
