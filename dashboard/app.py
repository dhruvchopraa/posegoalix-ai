from pathlib import Path

import pandas as pd
import streamlit as st


DATA_DIR = Path("data/sessions")


def load_session_files():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(DATA_DIR.glob("session_*.csv"), reverse=True)


def load_session(file_path):
    df = pd.read_csv(file_path)

    if "reaction_time" in df.columns:
        df["reaction_time"] = pd.to_numeric(df["reaction_time"], errors="coerce")

    return df


def calculate_summary(df):
    total_shots = len(df)
    total_saves = len(df[df["result"] == "save"])
    total_misses = len(df[df["result"] == "miss"])

    save_rate = 0
    if total_shots > 0:
        save_rate = round((total_saves / total_shots) * 100, 1)

    avg_reaction_time = df["reaction_time"].dropna().mean()
    best_reaction_time = df["reaction_time"].dropna().min()

    final_score = 0
    if "score" in df.columns and len(df) > 0:
        final_score = int(df["score"].iloc[-1])

    best_streak = 0
    if "streak" in df.columns and len(df) > 0:
        best_streak = int(df["streak"].max())

    return {
        "total_shots": total_shots,
        "total_saves": total_saves,
        "total_misses": total_misses,
        "save_rate": save_rate,
        "avg_reaction_time": avg_reaction_time,
        "best_reaction_time": best_reaction_time,
        "final_score": final_score,
        "best_streak": best_streak,
    }


def get_zone_insights(df):
    if df.empty:
        return None, None

    zone_performance = (
        df.groupby("shot_name")["result"]
        .apply(lambda x: round((x == "save").mean() * 100, 1))
        .sort_values(ascending=False)
    )

    strongest_zone = zone_performance.index[0]
    weakest_zone = zone_performance.index[-1]

    return strongest_zone, weakest_zone


def main():
    st.set_page_config(
        page_title="PoseGoalix AI Dashboard",
        page_icon="⚽",
        layout="wide",
    )

    st.title("⚽ PoseGoalix AI Performance Dashboard")
    st.caption("Session analytics from your AI-powered football goalkeeper game.")

    session_files = load_session_files()

    if not session_files:
        st.warning("No session data found yet.")
        st.write("Play one full game first, then come back to this dashboard.")
        return

    selected_file = st.sidebar.selectbox(
        "Choose a session",
        session_files,
        format_func=lambda file: file.name,
    )

    df = load_session(selected_file)
    summary = calculate_summary(df)
    strongest_zone, weakest_zone = get_zone_insights(df)

    st.sidebar.success(f"Loaded: {selected_file.name}")

    if "detector" in df.columns and df["detector"].notna().any():
        detector = str(df["detector"].dropna().iloc[0])
        label = "trained classifier" if detector == "ml" else "rule-based detector"
        st.sidebar.info(f"Detector: {label}")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Final Score", summary["final_score"])
    col2.metric("Save Rate", f"{summary['save_rate']}%")
    col3.metric("Saves", f"{summary['total_saves']}/{summary['total_shots']}")
    col4.metric("Best Streak", summary["best_streak"])

    col5, col6 = st.columns(2)

    avg_rt = summary["avg_reaction_time"]
    best_rt = summary["best_reaction_time"]

    col5.metric(
        "Average Reaction Time",
        "N/A" if pd.isna(avg_rt) else f"{avg_rt:.3f}s",
    )

    col6.metric(
        "Best Reaction Time",
        "N/A" if pd.isna(best_rt) else f"{best_rt:.3f}s",
    )

    st.divider()

    st.subheader("Performance Insights")

    if strongest_zone and weakest_zone:
        c1, c2 = st.columns(2)

        c1.success(f"Strongest zone: {strongest_zone}")
        c2.error(f"Weakest zone: {weakest_zone}")

        st.info(
            f"Recommendation: focus on improving {weakest_zone.lower()} saves in your next session."
        )

    st.divider()

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Save Rate by Shot Zone")

        zone_save_rate = (
            df.groupby("shot_name")["result"]
            .apply(lambda x: round((x == "save").mean() * 100, 1))
            .reset_index(name="save_rate")
        )

        st.bar_chart(
            zone_save_rate,
            x="shot_name",
            y="save_rate",
        )

    with right_col:
        st.subheader("Result Distribution")

        result_counts = df["result"].value_counts().reset_index()
        result_counts.columns = ["result", "count"]

        st.bar_chart(
            result_counts,
            x="result",
            y="count",
        )

    st.divider()

    st.subheader("Reaction Time Trend")

    reaction_df = df.dropna(subset=["reaction_time"])

    if reaction_df.empty:
        st.write("No reaction time data available yet.")
    else:
        st.line_chart(
            reaction_df,
            x="shot_number",
            y="reaction_time",
        )

    st.divider()

    st.subheader("Difficulty Breakdown")

    difficulty_counts = df["difficulty"].value_counts().reset_index()
    difficulty_counts.columns = ["difficulty", "shots"]

    st.bar_chart(
        difficulty_counts,
        x="difficulty",
        y="shots",
    )

    st.divider()

    st.subheader("Raw Session Data")
    st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    main()