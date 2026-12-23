"""Read-only analytics dashboard for NarrativeFlow Health."""
from pathlib import Path
import sqlite3
import pandas as pd
import streamlit as st
import altair as alt
from research_intelligence import render_research_intelligence

BASE = Path(__file__).resolve().parent
DB = BASE / "health.db"
st.set_page_config(page_title="NarrativeFlow Health", page_icon="📊", layout="wide")
TOPICS = [
    "AI Bias and Patient Safety", "Clinical Decision Support",
    "Electronic Health Records", "Generative AI in Healthcare", "Health Informatics",
    "Healthcare Data Privacy", "Healthcare Predictive Analytics", "Medical Imaging"
]
KEYS = ["source", "source_id", "data_mode"]
COLOR = "#087f8c"

def read(sql, params=()):
    with sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True) as con:
        return pd.read_sql_query(sql, con, params=params)

def table(name):
    return read(f"SELECT * FROM {name}")

def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, f"{value:,}" if isinstance(value, int) else value)

def bars(frame, label, value, color=COLOR):
    if frame.empty:
        st.info("No matching records.")
        return
    c = alt.Chart(frame).mark_bar(color=color, cornerRadiusEnd=3).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)),
        x=alt.X(f"{value}:Q", title=None, scale=alt.Scale(zero=True)),
        tooltip=[label, value]
    ).properties(height=max(120, 34 * len(frame)))
    st.altair_chart(c, width="stretch")

def filter_topic(records, links, topics):
    if not topics:
        return records
    matched = links[links["topic"].isin(topics)][KEYS].drop_duplicates()
    return records.merge(matched, on=KEYS, how="inner")

def topic_counts(records, links):
    pairs = links.merge(records[KEYS].drop_duplicates(), on=KEYS, how="inner")
    return (pairs.groupby("topic").size().rename("records").reset_index()
            .sort_values("records", ascending=False))

def add_topic_text(records, links):
    labels = (links.groupby(KEYS)["topic"]
              .agg(lambda x: "; ".join(sorted(set(x)))).rename("topics").reset_index())
    return records.merge(labels, on=KEYS, how="left")

def explorer(records, links, video=False):
    records = add_topic_text(records, links)
    cols = ["title", "topics", "published_date"]
    if "journal" in records:
        cols.append("journal")
    if "has_abstract" in records:
        cols.append("has_abstract")
    cols.append("url")
    if video:
        cols.insert(-1, "last_checked")
    st.dataframe(
        records[cols].sort_values("published_date", ascending=False),
        hide_index=True, width="stretch",
        column_config={
            "title": st.column_config.TextColumn("Title", width="large"),
            "topics": st.column_config.TextColumn("Search topics", width="medium"),
            "published_date": "Publication date",
            "journal": "Journal", "has_abstract": "Abstract available",
            "last_checked": "Metadata checked (UTC)",
            "url": st.column_config.LinkColumn("Source", display_text="Open")
        }
    )

def scope(records, links, prefix, keyword=False):
    left, right = st.columns([1, 2])
    years = sorted(records["year"].dropna().unique().tolist(), reverse=True)
    selected_years = left.multiselect("Publication year", years, key=prefix+"year")
    topics = right.multiselect("Search topics (any selected)", TOPICS, key=prefix+"topic")
    result = records.copy()
    if selected_years:
        result = result[result["year"].isin(selected_years)]
    result = filter_topic(result, links, topics)
    if keyword:
        q = st.text_input("Find a title", key=prefix+"search").strip()
        if q:
            result = result[result.title.str.contains(q, case=False, regex=False, na=False)]
    return result

st.sidebar.title("NarrativeFlow Health")
page = st.sidebar.radio("Explore", [
    "Research overview", "Publication explorer", "ML classification",
    "Research intelligence", "YouTube explorer", "Pipeline health"
])
st.sidebar.button("Reload database")
st.sidebar.caption("Local SQLite · live records only · read-only")
st.title(page)
st.info("Public research snapshot. YouTube metadata is not included in this deployment.")

if not DB.is_file():
    st.error("health.db was not found. Place this dashboard in your narrativeflow_health folder.")
    st.stop()

try:
    available = set(read("SELECT name FROM sqlite_master WHERE type='table'")["name"])
    if not {"records", "record_topics", "runs", "rejects"}.issubset(available):
        st.error("Some required pipeline tables are missing. Complete the collection steps first.")
        st.stop()
    records = read("SELECT * FROM records WHERE data_mode='live'")
    links = read("SELECT * FROM record_topics WHERE data_mode='live'").drop_duplicates(KEYS+["topic"])
    records["year"] = records["published_date"].str.extract(r"^(\d{4})", expand=False)
    pub = records[records.source.eq("pubmed")].copy()
    pub_links = links[links.source.eq("pubmed")]
    if "publication_metadata" in available:
        md = read("SELECT source,source_id,data_mode,journal FROM publication_metadata WHERE source='pubmed' AND data_mode='live'")
        pub = pub.merge(md.drop_duplicates(KEYS), on=KEYS, how="left")
    if "publication_abstracts" in available:
        ab = read("SELECT source,source_id,data_mode, CASE WHEN TRIM(COALESCE(abstract_text,'')) <> '' THEN 1 ELSE 0 END AS has_abstract FROM publication_abstracts WHERE source='pubmed' AND data_mode='live'")
        pub = pub.merge(ab.drop_duplicates(KEYS), on=KEYS, how="left")
        pub["has_abstract"] = pub["has_abstract"].fillna(0).astype(bool)
except (sqlite3.Error, pd.errors.DatabaseError) as exc:
    st.error(f"Database schema could not be read: {exc}")
    st.stop()

if page == "Research overview":
    st.caption("AI in health informatics | PubMed search sample")
    selected = scope(pub, pub_links, "overview")
    counts = topic_counts(selected, pub_links)
    tagged = len(filter_topic(selected, pub_links, TOPICS))
    items = [("Research publications", len(selected)), ("Search-tagged", tagged),
             ("Topic associations", int(counts.records.sum()))]
    if "has_abstract" in selected:
        items.append(("Abstracts available", int(selected.has_abstract.sum())))
    metrics(items)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Research by topic")
        bars(counts, "topic", "records")
        st.caption("A publication may match multiple search topics.")
    with c2:
        st.subheader("Publications by year")
        yearly = selected.groupby("year").size().rename("publications").reset_index()
        if not yearly.empty:
            st.altair_chart(alt.Chart(yearly).mark_bar(color=COLOR).encode(
                x=alt.X("year:N", title="Publication year", sort="ascending"),
                y=alt.Y("publications:Q", title="Publications"),
                tooltip=["year","publications"]
            ).properties(height=300), width="stretch")
        else:
            st.info("No matching records.")
        st.caption("Search-sample counts only, not total research output. Future issue dates may appear in PubMed metadata.")
    if "journal" in selected:
        st.subheader("Most represented journals")
        journal_counts = selected.dropna(subset=["journal"]).groupby("journal").size().rename("publications").reset_index().nlargest(10,"publications")
        bars(journal_counts, "journal", "publications")

elif page == "Publication explorer":
    st.caption("Inspect individual publications and their original source.")
    selected = scope(pub, pub_links, "pub", keyword=True)
    if "journal" in selected:
        journals = sorted(selected.journal.dropna().unique())
        journal = st.selectbox("Journal", ["All journals"] + journals)
        if journal != "All journals":
            selected = selected[selected.journal.eq(journal)]
    st.metric("Matching publications", f"{len(selected):,}")
    explorer(selected, pub_links)
    st.caption("Search-derived categories are not expert-reviewed labels.")

elif page == "Research intelligence":
    render_research_intelligence()

elif page == "ML classification":
    st.caption("Multi-label topic prediction using titles and abstracts")
    st.subheader("Model development benchmark")
    benchmark = pd.DataFrame({
        "model": ["V1", "V2", "V3"],
        "Micro F1": [.4156, .4156, .5723],
        "Macro F1": [.4160, .4160, .5614],
        "Exact match": [.1825, .1825, .3522]
    })
    metrics([("V3 micro F1", "0.5723"), ("V3 macro F1", "0.5614"), ("V3 exact match", "35.22%")])
    long = benchmark.melt("model", var_name="metric", value_name="score")
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("model:N", title=None), xOffset="metric:N",
        y=alt.Y("score:Q", scale=alt.Scale(domain=[0,1]), title="Score"),
        color=alt.Color("metric:N", title=None),
        tooltip=["model","metric",alt.Tooltip("score:Q",format=".4f")]
    ).properties(height=260), width="stretch")
    st.caption("Historical development results from the reported model runs, not recalculated by this dashboard. Labels came from search queries; independent expert validation is still needed.")
    st.subheader("Saved model predictions")
    if "model_predictions" not in available:
        st.info("Run the prediction script to populate model_predictions first.")
    else:
        predictions = read("SELECT * FROM model_predictions WHERE data_mode='live' AND source='pubmed'")
        if predictions.empty:
            st.info("No saved PubMed predictions.")
        else:
            versions = sorted(predictions.model_version.unique(), reverse=True)
            version = st.selectbox("Model version", versions)
            p = predictions[predictions.model_version.eq(version)]
            suggested = p[p.suggested.eq(1)]
            analyzed = p[KEYS].drop_duplicates().shape[0]
            with_suggestions = suggested[KEYS].drop_duplicates().shape[0]
            metrics([("Analyzed", analyzed), ("With suggestions", with_suggestions),
                     ("Without suggestions", analyzed-with_suggestions),
                     ("Topic suggestions", len(suggested))])
            bars(suggested.groupby("topic").size().rename("suggestions").reset_index(), "topic", "suggestions")
            selected_topic = st.selectbox("Filter suggested topic", ["All topics"]+TOPICS)
            min_score = st.slider("Minimum model score", 0.0, 1.0, 0.0, step=.05)
            view = suggested[suggested.score.ge(min_score)]
            if selected_topic != "All topics":
                view = view[view.topic.eq(selected_topic)]
            view = view.merge(pub[KEYS+["title","url"]], on=KEYS, how="left")
            st.dataframe(view[["title","topic","score","url"]].sort_values("score",ascending=False),
                hide_index=True, width="stretch", column_config={
                    "score": st.column_config.NumberColumn("Model score", format="%.3f"),
                    "url": st.column_config.LinkColumn("Source", display_text="Open"),
                    "title": st.column_config.TextColumn("Title", width="large")
                })
            st.caption("Suggestions remain separate from search tags. Scores are not calibrated probabilities of correctness; review before accepting.")

elif page == "YouTube explorer":
    st.caption("Discover public videos from the collected search sample.")
    video = records[records.source.eq("youtube")].copy()
    video_links = links[links.source.eq("youtube")]
    checked = video["refreshed_at"].fillna(video["collected_at"]) if "refreshed_at" in video else video["collected_at"]
    video["last_checked"] = pd.to_datetime(checked, errors="coerce", utc=True, format="mixed")
    now = pd.Timestamp.now(tz="UTC")
    fresh = video[video.last_checked.ge(now-pd.Timedelta(days=30)) & video.last_checked.le(now)].copy()
    stale = len(video)-len(fresh)
    if stale:
        st.warning(f"{stale:,} videos hidden because their metadata is stale or the refresh date is unknown. Refresh or remove expired/unavailable data in the pipeline.")
    selected = scope(fresh, video_links, "video", keyword=True)
    counts = topic_counts(selected, video_links)
    metrics([("Matching videos", len(selected)), ("Topic associations", int(counts.records.sum()))])
    st.subheader("Videos by search topic")
    bars(counts, "topic", "records")
    st.caption("Search results are capped samples, not measures of popularity or healthcare AI adoption.")
    explorer(selected, video_links, video=True)

else:
    st.caption("Collection history, validation and database integrity")
    runs = read("SELECT * FROM runs WHERE query <> 'synthetic fixtures' ORDER BY started_at DESC")
    metrics([("Live collection runs", len(runs)),
             ("Completed", int(runs.status.eq("completed").sum())),
             ("Failed", int(runs.status.eq("failed").sum())),
             ("Unique live records", len(records))])
    st.subheader("Collection outcomes across logged attempts")
    outcomes = pd.DataFrame({"outcome":["Accepted","Duplicates","Rejected"],
                             "records":[int(runs[c].fillna(0).sum()) for c in ["accepted","duplicates","rejected"]]})
    bars(outcomes, "outcome", "records")
    st.caption("These are historical attempt totals, not counts of unique records.")
    st.subheader("Recent collection runs")
    st.dataframe(runs[["source","started_at","status","fetched","accepted","duplicates","rejected","error"]], hide_index=True, width="stretch")
    st.subheader("Validation rejection reasons")
    reasons = read("SELECT r.reason, COUNT(*) AS attempts FROM rejects r JOIN runs p ON p.id=r.run_id WHERE p.query <> 'synthetic fixtures' GROUP BY r.reason ORDER BY attempts DESC")
    bars(reasons,"reason","attempts")
    st.subheader("Database integrity")
    if st.button("Run integrity checks"):
        try:
            integrity = read("PRAGMA integrity_check")
            fk = read("PRAGMA foreign_key_check")
            if integrity.iloc[0,0] == "ok" and fk.empty:
                st.success("Integrity check passed; no foreign key violations.")
            else:
                st.error("Database integrity issues detected.")
                st.dataframe(integrity)
                st.dataframe(fk)
        except (sqlite3.Error, pd.errors.DatabaseError) as exc:
            st.error(str(exc))
