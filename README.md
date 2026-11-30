# Personalized Podcast Recommender System — DSA 4060XA

**Author:** Sean Nderitu Githaiga  
**Course:** DSA 4060XA — Recommender Systems (United States International University - Africa)  
**Project Option:** Option 10 — Podcast Recommender  

---

## 1. Project Overview & Problem Formulation
Podcast catalogs suffer from severe long-tail concentration: a small fraction of chart-topping shows capture the majority of listener attention while thousands of niche shows remain undiscovered. This project designs, implements, evaluates, and demonstrates an end-to-end **Hybrid Podcast Recommender System** built on real Apple Podcasts explicit rating interactions.

* **Users:** `18,088` active podcast listeners (`user_id`)
* **Items:** `4,954` podcasts (`podcast_id`)
* **Interactions:** `249,597` explicit star ratings ($1\text{–}5\star$) spanning 2005–2023 (`99.7215%` matrix sparsity)
* **Objective:** Predict user-item rating affinity and generate explainable **Top-10 personalized podcast recommendations** that balance predictive accuracy with catalog coverage and long-tail discovery.

---

## 2. Repository Architecture

```text
DSA4060XA-Recommender-Project/
├── README.md                        # Project documentation, setup & results summary
├── requirements.txt                 # Reproducible Python dependencies
├── PROJECT_REPORT.pdf               # Full 10-page technical project report
├── data/
│   ├── raw/
│   │   ├── README.md                # Raw dataset provenance & k-core filtering log
│   │   └── raw_stats.json           # Exact pre- and post-filtering counts
│   └── cleaned/
│       ├── reviews_clean.csv        # 249,597 deduplicated k-core ratings
│       └── podcasts_clean.csv       # 4,954 podcast metadata records
├── notebooks/
│   ├── 01_data_understanding.ipynb  # Schema inspection & k-core filtering pipeline
│   ├── 02_eda.ipynb                 # Rating skew, sparsity & Lorenz concentration EDA
│   ├── 03_baseline.ipynb            # Bayesian Weighted Popularity baseline
│   ├── 04_personalized_model.ipynb  # Item-KNN Collaborative Filtering & 5 user case studies
│   ├── 05_advanced_model.ipynb      # Biased SVD Matrix Factorization & Hybrid tuning
│   └── 06_evaluation.ipynb            # Multi-metric test benchmark & beyond-accuracy plots
├── src/
│   ├── __init__.py
│   └── recommender.py               # Modular model classes & evaluation suite
├── app/
│   └── app.py                       # Interactive Streamlit demonstration prototype
└── images/
    ├── fig1_rating_and_activity_distributions.png
    ├── fig2_long_tail_and_temporal_trends.png
    ├── fig3_svd_and_hybrid_tuning.png
    ├── fig4_model_comparison_metrics.png
    └── fig5_beyond_accuracy_tradeoffs.png
```

---

## 3. Modeling Progression & Key Results

All models are evaluated on a strict **per-user chronological holdout split** (`195,333` training interactions, `18,088` validation interactions, and `36,176` held-out test interactions):

| Model | Test RMSE ↓ | Test MAE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | Catalog Coverage ↑ | Novelty (Bits) ↑ | Gini Index ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Bayesian Popularity (Baseline)** | 1.4026 | 1.1346 | 0.00130 | 0.00650 | 0.00349 | 0.48% | 9.71 | 0.9979 |
| **2. Item-KNN CF (Personalized)** | 1.2753 | **0.7849** | 0.00060 | 0.00350 | 0.00210 | **65.53%** | **12.71** | **0.7582** |
| **3. Biased SVD (Latent Factor)** | 1.2351 | 0.9181 | 0.00045 | 0.00250 | 0.00163 | 12.91% | 12.38 | 0.9788 |
| **4. Hybrid SVD + KNN ($\alpha = 0.65$)** | **1.1992** | 0.8608 | **0.00080** | **0.00475** | **0.00319** | 17.54% | 12.23 | 0.9676 |

### Key Takeaways
* **Best Overall Predictive Accuracy:** The **Hybrid SVD + Item-KNN model ($\alpha = 0.65$)** achieves the lowest test RMSE (**`1.1992`**), reducing squared error by **14.5%** over the Popularity baseline (`1.4026`) and outperforming both standalone Biased SVD (`1.2351`) and Item-KNN (`1.2753`).
* **Strongest Personalized Ranking:** Among personalized recommenders, the Hybrid model achieves the highest **NDCG@10 (`0.00319`)** and **Recall@10 (`0.00475`)**—improving personalized NDCG@10 by **+51.9%** over Item-KNN and **+95.7%** over Biased SVD.
* **Long-Tail Discovery & Fairness:** While the Popularity baseline recommends only **0.48%** of the catalog (`24` shows, Gini `0.9979`), Item-KNN expands exposure to **65.53%** of all shows (`Gini = 0.7582`), and the Hybrid model delivers a **36.5×** coverage expansion (`17.54%`) while raising novelty by **+2.52 bits**.

---

## 4. Quickstart & Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the interactive Streamlit prototype
streamlit run app/app.py
```
