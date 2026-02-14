import datetime as dt
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.utils.data_prep import (
    SyntheticEventConfig,
    generate_synthetic_events,
    aggregate_windows,
)
from src.detect.change_point import find_change_times
from src.explain.root_cause import build_root_cause_report
from src.explain.gemini_client import explain_incident


load_dotenv()


@st.cache_data(show_spinner=False)
def generate_data(seed: int = 42):
    events, true_change = generate_synthetic_events(
        SyntheticEventConfig(seed=seed)
    )
    windows = aggregate_windows(events, freq="5min")
    return events, windows, true_change


def main() -> None:
    st.set_page_config(
        page_title="Neural Time Machine",
        page_icon="⏱️",
        layout="wide",
    )

    st.title("Neural Time Machine ⏱️")
    st.caption(
        "Detect when reality changed in your logs, and explain **why** it happened."
    )

    with st.sidebar:
        st.header("Controls")
        seed = st.slider("Random seed", 1, 9999, 42, step=1)
        metric = st.selectbox(
            "Metric to monitor",
            ["avg_latency_ms", "p95_latency_ms", "error_rate"],
            index=0,
        )
        st.markdown("---")
        st.markdown(
            "**Gemini explanations** use your `GEMINI_API_KEY` from the environment."
        )

    events, windows, true_change = generate_data(seed)

    st.subheader("1. Timeline & detected change points")
    col1, col2 = st.columns([3, 1])

    with col1:
        metric_series = windows.set_index("timestamp")[metric]
        chart_df = pd.DataFrame(
            {
                "timestamp": metric_series.index,
                metric: metric_series.values,
            }
        )
        st.line_chart(
            chart_df,
            x="timestamp",
            y=metric,
        )

    from src.detect.change_point import ChangePointResult  # local import to avoid circulars

    result: ChangePointResult = find_change_times(
        windows, metric_col=metric, time_col="timestamp", max_points=3
    )

    with col2:
        if not result.change_times:
            st.error("No clear change points found.")
        else:
            st.markdown("**Detected breakpoints**")
            for i, t in enumerate(result.change_times):
                st.write(f"{i + 1}. {t}")
            st.markdown("---")
            st.markdown("**Ground-truth injected change**")
            st.write(true_change)

    if not result.change_times:
        return

    st.subheader("2. Incident report")
    selected_time = st.selectbox(
        "Select a detected breakpoint",
        options=result.change_times,
        format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"),
    )

    report = build_root_cause_report(
        events=events, change_time=selected_time.to_pydatetime(), window_minutes=60
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(
            "Avg latency BEFORE (ms)",
            f"{report.latency_before:.1f}",
        )
    with m2:
        st.metric(
            "Avg latency AFTER (ms)",
            f"{report.latency_after:.1f}",
            delta=f"{report.latency_after - report.latency_before:.1f}",
        )
    with m3:
        st.metric(
            "Error rate BEFORE",
            f"{report.error_before:.3f}",
        )
    with m4:
        st.metric(
            "Error rate AFTER",
            f"{report.error_after:.3f}",
            delta=f"{report.error_after - report.error_before:.3f}",
        )

    st.markdown("### Top affected segments")
    seg_rows = [
        {
            "segment": s.key,
            "metric": s.metric,
            "before": s.before,
            "after": s.after,
            "delta": s.delta,
        }
        for s in report.top_segments
    ]
    if seg_rows:
        st.dataframe(seg_rows, use_container_width=True)
    else:
        st.info("No strong segment-level shifts detected in this window.")

    st.markdown("### SHAP feature importance (BEFORE vs AFTER classifier)")
    shap_df = pd.DataFrame(report.shap_importance)
    st.bar_chart(shap_df, x="feature", y="importance")

    st.markdown("### Gemini narrative explanation")
    if st.button("Generate explanation with Gemini"):
        with st.spinner("Calling Gemini…"):
            summary_stats = {
                "latency_before": report.latency_before,
                "latency_after": report.latency_after,
                "error_before": report.error_before,
                "error_after": report.error_after,
            }
            top_segments = seg_rows[:5]
            explanation = explain_incident(
                change_time=report.change_time.isoformat(),
                summary_stats=summary_stats,
                top_segments=top_segments,
                shap_importance=report.shap_importance[:5],
            )
            st.markdown(explanation)
    else:
        st.caption(
            "Click the button above to let Gemini turn this into a human-readable incident story."
        )


if __name__ == "__main__":
    main()

