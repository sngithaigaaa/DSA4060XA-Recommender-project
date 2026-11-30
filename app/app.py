"""
Interactive Streamlit Prototype — Podcast Recommender System (DSA 4060XA)
Run locally via: streamlit run app/app.py
"""

import os
import sys
import json
import pandas as pd
import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from recommender import (
    chronological_user_split,
    BayesianPopularityRecommender,
    ItemKNNRecommender,
    BiasedSVDRecommender,
    HybridRecommender,
)

st.set_page_config(page_title="Podcast Recommender — DSA 4060XA", page_icon="🎙️", layout="wide")


@st.cache_resource
def load_engine():
    reviews = pd.read_csv(os.path.join(ROOT_DIR, "data/cleaned/reviews_clean.csv"), dtype={"user_id": str, "podcast_id": str})
    podcasts = pd.read_csv(os.path.join(ROOT_DIR, "data/cleaned/podcasts_clean.csv"), dtype={"podcast_id": str})
    train_df, val_df, test_df = chronological_user_split(reviews, n_val=1, n_test=2, random_state=42)

    pop_model = BayesianPopularityRecommender(m=50.0).fit(train_df)
    knn_model = ItemKNNRecommender(k_neighbors=10, shrinkage=10.0, min_sim=0.01).fit(train_df)
    svd_model = BiasedSVDRecommender(n_factors=80, reg_bias=10.0, random_state=42).fit(train_df)
    hybrid_model = HybridRecommender(svd_model=svd_model, knn_model=knn_model, alpha=0.65)

    pop_counts = train_df["podcast_id"].value_counts().to_dict()
    pop_means = train_df.groupby("podcast_id")["rating"].mean().to_dict()
    return reviews, podcasts, train_df, test_df, pop_model, knn_model, svd_model, hybrid_model, pop_counts, pop_means


reviews, podcasts, train_df, test_df, pop_model, knn_model, svd_model, hybrid_model, pop_counts, pop_means = load_engine()
pod_meta = podcasts.set_index("podcast_id").to_dict(orient="index")

st.title("🎙️ Personalized Podcast Recommender System")
st.caption("DSA 4060XA Individual Project | Dataset: Apple Podcasts Reviews k-Core Subset (249,597 Interactions · 18,088 Listeners · 4,954 Podcasts)")

tab1, tab2, tab3 = st.tabs([
    "1️⃣ Existing Listener Recommendations",
    "2️⃣ Cold-Start New Listener Mode",
    "3️⃣ Model Benchmark & Responsible AI",
])

with tab1:
    col_left, col_right = st.columns([1, 2])
    with col_left:
        st.subheader("Listener & Model Controls")
        active_users = train_df["user_id"].value_counts().loc[lambda s: (s >= 8) & (s <= 40)].index.tolist()[:300]
        selected_user = st.selectbox("Select Listener ID (`user_id`)", active_users, index=0)
        model_choice = st.radio(
            "Recommendation Algorithm",
            [
                "Hybrid SVD + Item-KNN (Recommended)",
                "Biased SVD (Latent Factor Model)",
                "Item-KNN Collaborative Filtering",
                "Bayesian Popularity (Baseline)",
            ],
        )
        alpha_val = st.slider("Hybrid SVD Weight (α)", 0.0, 1.0, 0.65, 0.05)
        top_n = st.slider("Number of Recommendations (Top-N)", 5, 15, 10)

        u_hist = train_df[train_df["user_id"] == selected_user].sort_values(["rating", "created_at"], ascending=[False, False])
        st.markdown(f"**Training History:** `{len(u_hist)}` rated podcasts | **Mean Rating:** `{u_hist['rating'].mean():.2f}★`")
        hist_display = u_hist[["podcast_id", "rating", "created_at"]].head(8).copy()
        hist_display["Show_Ratings_Count"] = hist_display["podcast_id"].map(lambda x: pop_counts.get(x, 0))
        st.dataframe(hist_display, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader(f"Top-{top_n} Personalized Podcast Recommendations")
        seen = set(u_hist["podcast_id"])
        if model_choice.startswith("Hybrid"):
            hybrid_model.alpha = alpha_val
            recs = hybrid_model.recommend(selected_user, seen_items=seen, top_k=top_n)
        elif model_choice.startswith("Biased SVD"):
            recs = svd_model.recommend(selected_user, seen_items=seen, top_k=top_n)
        elif model_choice.startswith("Item-KNN"):
            recs = knn_model.recommend(selected_user, seen_items=seen, top_k=top_n)
        else:
            recs = pop_model.recommend(selected_user, seen_items=seen, top_k=top_n)

        rec_rows = []
        for rank, (pid, pred_r, expl) in enumerate(recs, 1):
            meta = pod_meta.get(pid, {})
            rec_rows.append({
                "Rank": rank,
                "Podcast ID": pid,
                "Title": meta.get("title", f"Podcast {pid}"),
                "Pred Rating": f"{pred_r:.2f} ★",
                "Community Avg": f"{pop_means.get(pid, 0):.2f} ★ ({pop_counts.get(pid, 0)})",
                "Why Recommended": expl,
            })
        st.dataframe(pd.DataFrame(rec_rows), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Cold-Start Onboarding: Select 2–5 Seed Podcasts You Enjoy")
    st.write("For a new listener with zero rating history, the engine uses Item-KNN co-occurrence similarity to surface immediate personalized recommendations.")
    popular_seeds = pop_model.item_stats_.head(100)["podcast_id"].tolist()
    seed_labels = {pid: f"{pid} (Avg {pop_means.get(pid,0):.2f}★, {pop_counts.get(pid,0)} reviews)" for pid in popular_seeds}
    chosen_seeds = st.multiselect(
        "Choose seed podcasts:",
        options=popular_seeds,
        default=popular_seeds[:3],
        format_func=lambda x: seed_labels[x],
    )
    if chosen_seeds:
        cold_recs = knn_model.recommend_from_seed_items(chosen_seeds, top_k=10)
        cold_df = pd.DataFrame([
            {
                "Rank": i + 1,
                "Podcast ID": pid,
                "Estimated Affinity": f"{sc:.2f} ★",
                "Community Reviews": pop_counts.get(pid, 0),
                "Explanation": expl,
            }
            for i, (pid, sc, expl) in enumerate(cold_recs)
        ])
        st.dataframe(cold_df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Offline Evaluation Comparison & Responsible AI Audit")
    c1, c2 = st.columns(2)
    with c1:
        st.image(os.path.join(ROOT_DIR, "images/fig4_model_comparison_metrics.png"), caption="Rating Error & Top-10 Ranking Metrics")
    with c2:
        st.image(os.path.join(ROOT_DIR, "images/fig5_beyond_accuracy_tradeoffs.png"), caption="Catalog Coverage, Novelty & Popularity Concentration")
