import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt

BASE = Path(__file__).resolve().parent
DB = BASE / "research_analytics.db"


def read_table(table):

    with sqlite3.connect(
        DB.as_uri() + "?mode=ro",
        uri=True
    ) as con:

        return pd.read_sql_query(
            f"SELECT * FROM {table}", con
        )


def render_research_intelligence():

    if not DB.exists():
        st.warning("Run the research analytics scripts first.")
        return

    keywords = read_table("research_keywords")
    themes = read_table("discovered_themes")
    labels = read_table("theme_labels")
    relationships = read_table("topic_relationships")

    themes = themes.merge(labels, on="theme_id")

    c1, c2, c3 = st.columns(3)

    c1.metric("Extracted Keywords", len(keywords))
    c2.metric("Discovered Themes", len(themes))
    c3.metric("Topic Relationships", len(relationships))

    tab1, tab2, tab3 = st.tabs([
        "Keyword Analysis",
        "Discovered Themes",
        "Topic Relationships"
    ])

    with tab1:

        st.subheader("Research Keyword Extraction")

        topic = st.selectbox(
            "Select Research Category",
            sorted(keywords["topic"].unique())
        )

        selected = keywords[keywords["topic"] == topic]

        chart = alt.Chart(selected).mark_bar(
            color="#087f8c"
        ).encode(
            x=alt.X("tfidf_score:Q", title="TF-IDF Score"),
            y=alt.Y("keyword:N", sort="-x", title=None),
            tooltip=[
                "keyword",
                "tfidf_score",
                "document_count"
            ]
        ).properties(height=450)

        st.altair_chart(chart, use_container_width=True)

        st.dataframe(selected, hide_index=True)

    with tab2:

        st.subheader("Unsupervised Research Theme Discovery")

        chart = alt.Chart(themes).mark_bar(
            color="#2563eb"
        ).encode(
            x=alt.X(
                "publication_count:Q",
                title="Publications"
            ),
            y=alt.Y(
                "theme_name:N",
                sort="-x",
                title=None
            ),
            tooltip=[
                "theme_name",
                "publication_count",
                "top_keywords"
            ]
        ).properties(height=450)

        st.altair_chart(chart, use_container_width=True)

        selected_theme = st.selectbox(
            "Explore Research Theme",
            themes["theme_name"].tolist()
        )

        row = themes[
            themes["theme_name"] == selected_theme
        ].iloc[0]

        st.metric(
            "Publications",
            int(row["publication_count"])
        )

        st.write("**Key concepts:**")
        st.write(row["top_keywords"])

        st.caption(
            "Themes are exploratory NMF results with "
            "human-interpreted labels."
        )

    with tab3:

        st.subheader("Research Topic Relationship Matrix")

        reversed_pairs = relationships.rename(
            columns={
                "topic_a": "topic_b",
                "topic_b": "topic_a"
            }
        )

        matrix = pd.concat(
            [relationships, reversed_pairs],
            ignore_index=True
        )

        metric = st.selectbox(
            "Relationship Measure",
            ["shared_publications", "jaccard_similarity"],
            format_func=lambda x: {
                "shared_publications": "Shared publications",
                "jaccard_similarity": "Jaccard similarity"
            }[x]
        )

        heatmap = alt.Chart(matrix).mark_rect().encode(
            x=alt.X("topic_a:N", title=None),
            y=alt.Y("topic_b:N", title=None),
            color=alt.Color(
                f"{metric}:Q",
                scale=alt.Scale(scheme="tealblues")
            ),
            tooltip=[
                "topic_a",
                "topic_b",
                "shared_publications",
                alt.Tooltip(
                    "jaccard_similarity:Q",
                    format=".2%"
                )
            ]
        ).properties(height=420)

        st.altair_chart(
            heatmap,
            use_container_width=True
        )

        st.subheader("Strongest Topic Connections")

        st.dataframe(
            relationships.sort_values(
                metric,
                ascending=False
            ),
            hide_index=True
        )

        st.caption(
            "Relationships represent overlapping "
            "search-derived categories, not causation."
        )