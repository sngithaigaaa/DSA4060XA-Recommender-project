"""
Modular Recommender System Engine for DSA 4060XA Individual Project.
Implements:
1. BayesianPopularityRecommender (Non-personalized baseline)
2. ItemKNNRecommender (Item-based Collaborative Filtering with mean-centered cosine & shrinkage)
3. BiasedSVDRecommender (Regularized Biased Matrix Factorization via Truncated SVD)
4. HybridRecommender (Weighted convex combination of Biased SVD and Item-KNN)
5. RecommenderEvaluator (RMSE, MAE, Precision@K, Recall@K, NDCG@K, Coverage, Diversity, Novelty, Popularity Bias)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.utils.extmath import randomized_svd


def chronological_user_split(
    reviews: pd.DataFrame,
    n_val: int = 1,
    n_test: int = 2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Per-user chronological split holding out the most recent `n_test` interactions
    for testing and `n_val` preceding interactions for validation.
    Every user has >= 8 interactions from k-core filtering, guaranteeing >= 5 train items.
    """
    df = reviews.copy()
    if "created_at" in df.columns:
        df = df.sort_values(["user_id", "created_at", "podcast_id"]).reset_index(drop=True)
    else:
        df = df.sample(frac=1.0, random_state=random_state).sort_values("user_id").reset_index(drop=True)

    df["_rank_desc"] = df.groupby("user_id").cumcount(ascending=False)
    test_df = df[df["_rank_desc"] < n_test].drop(columns=["_rank_desc"]).reset_index(drop=True)
    val_df = df[(df["_rank_desc"] >= n_test) & (df["_rank_desc"] < n_test + n_val)].drop(columns=["_rank_desc"]).reset_index(drop=True)
    train_df = df[df["_rank_desc"] >= n_test + n_val].drop(columns=["_rank_desc"]).reset_index(drop=True)
    return train_df, val_df, test_df


class BayesianPopularityRecommender:
    """Non-personalized baseline ranking podcasts via IMDB-style Bayesian weighted average."""

    def __init__(self, m: float = 50.0):
        self.m = float(m)
        self.global_mean_: float = 0.0
        self.item_stats_: pd.DataFrame | None = None
        self.ranked_items_: list[str] = []
        self.score_map_: dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame) -> "BayesianPopularityRecommender":
        self.global_mean_ = float(train_df["rating"].mean())
        stats = (
            train_df.groupby("podcast_id")["rating"]
            .agg(vote_count="count", mean_rating="mean")
            .reset_index()
        )
        v = stats["vote_count"].astype(float)
        R = stats["mean_rating"].astype(float)
        stats["bayesian_score"] = (v / (v + self.m)) * R + (self.m / (v + self.m)) * self.global_mean_
        stats = stats.sort_values(["bayesian_score", "vote_count"], ascending=[False, False]).reset_index(drop=True)
        self.item_stats_ = stats
        self.ranked_items_ = stats["podcast_id"].tolist()
        self.score_map_ = dict(zip(stats["podcast_id"], stats["bayesian_score"]))
        return self

    def predict_rating(self, user_id: str, podcast_id: str) -> float:
        return float(self.score_map_.get(podcast_id, self.global_mean_))

    def predict_pairs(self, pairs_df: pd.DataFrame) -> np.ndarray:
        return np.array([self.score_map_.get(pid, self.global_mean_) for pid in pairs_df["podcast_id"]], dtype=np.float64)

    def recommend(self, user_id: str, seen_items: set[str], top_k: int = 10) -> list[tuple[str, float, str]]:
        recs = []
        for pid in self.ranked_items_:
            if pid not in seen_items:
                score = self.score_map_[pid]
                row = self.item_stats_[self.item_stats_["podcast_id"] == pid].iloc[0]
                expl = (
                    f"Popular chart-topper: Bayesian score {score:.2f}/5.00 "
                    f"({int(row['vote_count'])} community ratings, avg {row['mean_rating']:.2f}★)"
                )
                recs.append((pid, float(score), expl))
                if len(recs) >= top_k:
                    break
        return recs


class ItemKNNRecommender:
    """
    Item-Based Collaborative Filtering using mean-centered cosine similarity
    with significance shrinkage and top-K neighborhood aggregation.
    """

    def __init__(self, k_neighbors: int = 30, shrinkage: float = 10.0, min_sim: float = 0.01):
        self.k_neighbors = int(k_neighbors)
        self.shrinkage = float(shrinkage)
        self.min_sim = float(min_sim)

    def fit(self, train_df: pd.DataFrame) -> "ItemKNNRecommender":
        self.global_mean_ = float(train_df["rating"].mean())
        self.users_ = sorted(train_df["user_id"].unique())
        self.items_ = sorted(train_df["podcast_id"].unique())
        self.user_to_idx_ = {u: i for i, u in enumerate(self.users_)}
        self.item_to_idx_ = {p: i for i, p in enumerate(self.items_)}

        n_users = len(self.users_)
        n_items = len(self.items_)

        u_idx = train_df["user_id"].map(self.user_to_idx_).to_numpy()
        i_idx = train_df["podcast_id"].map(self.item_to_idx_).to_numpy()
        ratings = train_df["rating"].to_numpy(dtype=np.float64)

        self.R_ = sparse.csr_matrix((ratings, (u_idx, i_idx)), shape=(n_users, n_items))

        # Compute item means and user means for baseline bias adjustment
        item_counts = np.asarray((self.R_ > 0).sum(axis=0)).ravel()
        item_sums = np.asarray(self.R_.sum(axis=0)).ravel()
        self.item_means_ = np.where(item_counts > 0, item_sums / np.maximum(1, item_counts), self.global_mean_)

        user_counts = np.asarray((self.R_ > 0).sum(axis=1)).ravel()
        user_sums = np.asarray(self.R_.sum(axis=1)).ravel()
        self.user_means_ = np.where(user_counts > 0, user_sums / np.maximum(1, user_counts), self.global_mean_)

        # Mean-center ratings by item mean on observed entries
        centered_vals = ratings - self.item_means_[i_idx]
        R_centered = sparse.csr_matrix((centered_vals, (u_idx, i_idx)), shape=(n_users, n_items))

        # Normalize columns to compute cosine similarity
        col_norms = np.sqrt(np.asarray(R_centered.power(2).sum(axis=0)).ravel())
        col_norms[col_norms == 0] = 1.0
        R_norm = R_centered @ sparse.diags(1.0 / col_norms)

        # Item-item cosine similarity & co-rating counts
        sim_dense = (R_norm.T @ R_norm).toarray()
        np.fill_diagonal(sim_dense, 0.0)

        binary_R = (self.R_ > 0).astype(np.float32)
        co_counts = (binary_R.T @ binary_R).toarray()
        shrink_factor = co_counts / (co_counts + self.shrinkage)
        sim_dense = sim_dense * shrink_factor

        # Keep only top-K positive neighbors per item
        self.top_nbr_idx_ = np.zeros((n_items, self.k_neighbors), dtype=np.int32)
        self.top_nbr_sim_ = np.zeros((n_items, self.k_neighbors), dtype=np.float32)

        for i in range(n_items):
            row = sim_dense[i]
            pos = np.where(row > self.min_sim)[0]
            if len(pos) > 0:
                if len(pos) > self.k_neighbors:
                    top_k = pos[np.argpartition(row[pos], -self.k_neighbors)[-self.k_neighbors :]]
                    top_k = top_k[np.argsort(row[top_k])[::-1]]
                else:
                    top_k = pos[np.argsort(row[pos])[::-1]]
                self.top_nbr_idx_[i, : len(top_k)] = top_k
                self.top_nbr_sim_[i, : len(top_k)] = row[top_k]

        self.sim_matrix_ = sim_dense.astype(np.float32)
        return self

    def _baseline_est(self, u: int, i: int) -> float:
        return self.global_mean_ + (self.user_means_[u] - self.global_mean_) + (self.item_means_[i] - self.global_mean_)

    def predict_rating(self, user_id: str, podcast_id: str) -> float:
        u = self.user_to_idx_.get(user_id)
        i = self.item_to_idx_.get(podcast_id)
        if u is None and i is None:
            return self.global_mean_
        if u is None:
            return float(self.item_means_[i])
        if i is None:
            return float(self.user_means_[u])

        b_ui = self._baseline_est(u, i)
        user_row = self.R_.getrow(u)
        rated_items = user_row.indices
        rated_vals = user_row.data
        if len(rated_items) == 0:
            return float(np.clip(b_ui, 1.0, 5.0))

        sims = self.sim_matrix_[i, rated_items]
        mask = sims > self.min_sim
        if not np.any(mask):
            return float(np.clip(b_ui, 1.0, 5.0))

        sims = sims[mask]
        nbrs = rated_items[mask]
        vals = rated_vals[mask]
        if len(sims) > self.k_neighbors:
            top = np.argpartition(sims, -self.k_neighbors)[-self.k_neighbors :]
            sims, nbrs, vals = sims[top], nbrs[top], vals[top]

        b_uj = self.global_mean_ + (self.user_means_[u] - self.global_mean_) + (self.item_means_[nbrs] - self.global_mean_)
        pred = b_ui + np.sum(sims * (vals - b_uj)) / (np.sum(np.abs(sims)) + 1e-8)
        return float(np.clip(pred, 1.0, 5.0))

    def predict_pairs(self, pairs_df: pd.DataFrame) -> np.ndarray:
        return np.array(
            [self.predict_rating(u, p) for u, p in zip(pairs_df["user_id"], pairs_df["podcast_id"])],
            dtype=np.float64,
        )

    def score_all_items_for_user(self, user_id: str) -> np.ndarray:
        n_items = len(self.items_)
        u = self.user_to_idx_.get(user_id)
        if u is None:
            return self.item_means_.copy()

        b_u = self.global_mean_ + (self.user_means_[u] - self.global_mean_) + (self.item_means_ - self.global_mean_)
        user_row = self.R_.getrow(u)
        rated_items = user_row.indices
        rated_vals = user_row.data
        if len(rated_items) == 0:
            return np.clip(b_u, 1.0, 5.0)

        b_uj = self.global_mean_ + (self.user_means_[u] - self.global_mean_) + (self.item_means_[rated_items] - self.global_mean_)
        residuals = rated_vals - b_uj

        # Submatrix: all candidate items x user's rated items
        S_sub = np.maximum(0.0, self.sim_matrix_[:, rated_items])
        denom = S_sub.sum(axis=1)
        numer = S_sub @ residuals
        adj = np.where(denom > 0, numer / (denom + 1e-8), 0.0)
        return np.clip(b_u + adj, 1.0, 5.0)

    def recommend(self, user_id: str, seen_items: set[str], top_k: int = 10) -> list[tuple[str, float, str]]:
        scores = self.score_all_items_for_user(user_id)
        u = self.user_to_idx_.get(user_id)
        rated_items = self.R_.getrow(u).indices if u is not None else np.array([], dtype=int)
        rated_vals = self.R_.getrow(u).data if u is not None else np.array([], dtype=float)

        order = np.argsort(scores)[::-1]
        recs = []
        for idx in order:
            pid = self.items_[idx]
            if pid in seen_items:
                continue
            sc = float(scores[idx])
            if len(rated_items) > 0:
                sims = self.sim_matrix_[idx, rated_items]
                best_pos = int(np.argmax(sims))
                if sims[best_pos] > 0:
                    anchor_pid = self.items_[rated_items[best_pos]]
                    anchor_rating = rated_vals[best_pos]
                    expl = (
                        f"Similar to podcast {anchor_pid[:10]}… which you rated {anchor_rating:.1f}★ "
                        f"(item similarity = {sims[best_pos]:.3f})"
                    )
                else:
                    expl = f"Matches your baseline rating profile (predicted {sc:.2f}★)"
            else:
                expl = f"Cold-start item mean baseline ({sc:.2f}★)"
            recs.append((pid, sc, expl))
            if len(recs) >= top_k:
                break
        return recs

    def recommend_from_seed_items(self, seed_podcast_ids: list[str], top_k: int = 10) -> list[tuple[str, float, str]]:
        """Cold-start helper: recommend items most similar to a list of user-selected seed podcasts."""
        valid_seeds = [pid for pid in seed_podcast_ids if pid in self.item_to_idx_]
        if not valid_seeds:
            order = np.argsort(self.item_means_)[::-1][:top_k]
            return [(self.items_[i], float(self.item_means_[i]), "Top community-rated podcast") for i in order]

        seed_indices = [self.item_to_idx_[pid] for pid in valid_seeds]
        sim_scores = self.sim_matrix_[:, seed_indices].mean(axis=1)
        seen_set = set(valid_seeds)
        order = np.argsort(sim_scores)[::-1]
        recs = []
        for idx in order:
            pid = self.items_[idx]
            if pid in seen_set:
                continue
            best_seed_idx = seed_indices[int(np.argmax(self.sim_matrix_[idx, seed_indices]))]
            best_sim = float(self.sim_matrix_[idx, best_seed_idx])
            est_rating = float(np.clip(self.item_means_[idx] + 0.5 * best_sim, 1.0, 5.0))
            expl = f"Strong listener overlap with your selected podcast {self.items_[best_seed_idx][:10]}… (sim = {best_sim:.3f})"
            recs.append((pid, est_rating, expl))
            if len(recs) >= top_k:
                break
        return recs


class BiasedSVDRecommender:
    """
    Latent-Factor Matrix Factorization using regularized user/item biases
    combined with Truncated SVD on the residual interaction matrix.
    """

    def __init__(self, n_factors: int = 40, reg_bias: float = 10.0, random_state: int = 42):
        self.n_factors = int(n_factors)
        self.reg_bias = float(reg_bias)
        self.random_state = int(random_state)

    def fit(self, train_df: pd.DataFrame) -> "BiasedSVDRecommender":
        self.global_mean_ = float(train_df["rating"].mean())
        self.users_ = sorted(train_df["user_id"].unique())
        self.items_ = sorted(train_df["podcast_id"].unique())
        self.user_to_idx_ = {u: i for i, u in enumerate(self.users_)}
        self.item_to_idx_ = {p: i for i, p in enumerate(self.items_)}

        n_users = len(self.users_)
        n_items = len(self.items_)

        u_idx = train_df["user_id"].map(self.user_to_idx_).to_numpy()
        i_idx = train_df["podcast_id"].map(self.item_to_idx_).to_numpy()
        ratings = train_df["rating"].to_numpy(dtype=np.float64)

        # Alternating regularized estimation of item biases b_i and user biases b_u
        self.b_u_ = np.zeros(n_users, dtype=np.float64)
        self.b_i_ = np.zeros(n_items, dtype=np.float64)
        u_counts = np.bincount(u_idx, minlength=n_users).astype(np.float64)
        i_counts = np.bincount(i_idx, minlength=n_items).astype(np.float64)

        for _ in range(5):
            res_i = ratings - self.global_mean_ - self.b_u_[u_idx]
            sum_i = np.bincount(i_idx, weights=res_i, minlength=n_items)
            self.b_i_ = sum_i / (i_counts + self.reg_bias)

            res_u = ratings - self.global_mean_ - self.b_i_[i_idx]
            sum_u = np.bincount(u_idx, weights=res_u, minlength=n_users)
            self.b_u_ = sum_u / (u_counts + self.reg_bias)

        # Residual sparse matrix for Truncated SVD
        residuals = ratings - (self.global_mean_ + self.b_u_[u_idx] + self.b_i_[i_idx])
        R_res = sparse.csr_matrix((residuals, (u_idx, i_idx)), shape=(n_users, n_items))

        k = min(self.n_factors, min(n_users, n_items) - 1)
        U, s, Vt = randomized_svd(R_res, n_components=k, n_iter=7, random_state=self.random_state)
        self.U_ = U * np.sqrt(s)
        self.V_ = Vt.T * np.sqrt(s)
        self.singular_values_ = s
        return self

    def predict_rating(self, user_id: str, podcast_id: str) -> float:
        u = self.user_to_idx_.get(user_id)
        i = self.item_to_idx_.get(podcast_id)
        if u is None and i is None:
            return self.global_mean_
        if u is None:
            return float(np.clip(self.global_mean_ + self.b_i_[i], 1.0, 5.0))
        if i is None:
            return float(np.clip(self.global_mean_ + self.b_u_[u], 1.0, 5.0))
        pred = self.global_mean_ + self.b_u_[u] + self.b_i_[i] + float(np.dot(self.U_[u], self.V_[i]))
        return float(np.clip(pred, 1.0, 5.0))

    def predict_pairs(self, pairs_df: pd.DataFrame) -> np.ndarray:
        return np.array(
            [self.predict_rating(u, p) for u, p in zip(pairs_df["user_id"], pairs_df["podcast_id"])],
            dtype=np.float64,
        )

    def score_all_items_for_user(self, user_id: str) -> np.ndarray:
        u = self.user_to_idx_.get(user_id)
        if u is None:
            return np.clip(self.global_mean_ + self.b_i_, 1.0, 5.0)
        preds = self.global_mean_ + self.b_u_[u] + self.b_i_ + (self.V_ @ self.U_[u])
        return np.clip(preds, 1.0, 5.0)

    def recommend(self, user_id: str, seen_items: set[str], top_k: int = 10) -> list[tuple[str, float, str]]:
        scores = self.score_all_items_for_user(user_id)
        u = self.user_to_idx_.get(user_id)
        order = np.argsort(scores)[::-1]
        recs = []
        for idx in order:
            pid = self.items_[idx]
            if pid in seen_items:
                continue
            sc = float(scores[idx])
            latent_lift = float(np.dot(self.U_[u], self.V_[idx])) if u is not None else 0.0
            expl = (
                f"Latent taste alignment across {self.n_factors} dimensions "
                f"(predicted {sc:.2f}★, latent affinity lift {latent_lift:+.2f})"
            )
            recs.append((pid, sc, expl))
            if len(recs) >= top_k:
                break
        return recs


class HybridRecommender:
    """
    Hybrid Recommender combining Biased SVD latent-factor predictions with
    Item-KNN neighborhood signals: r_hat = alpha * r_SVD + (1 - alpha) * r_KNN.
    """

    def __init__(self, svd_model: BiasedSVDRecommender, knn_model: ItemKNNRecommender, alpha: float = 0.65):
        self.svd_model = svd_model
        self.knn_model = knn_model
        self.alpha = float(alpha)

    def predict_rating(self, user_id: str, podcast_id: str) -> float:
        p_svd = self.svd_model.predict_rating(user_id, podcast_id)
        p_knn = self.knn_model.predict_rating(user_id, podcast_id)
        return float(np.clip(self.alpha * p_svd + (1.0 - self.alpha) * p_knn, 1.0, 5.0))

    def predict_pairs(self, pairs_df: pd.DataFrame) -> np.ndarray:
        p_svd = self.svd_model.predict_pairs(pairs_df)
        p_knn = self.knn_model.predict_pairs(pairs_df)
        return np.clip(self.alpha * p_svd + (1.0 - self.alpha) * p_knn, 1.0, 5.0)

    def score_all_items_for_user(self, user_id: str) -> np.ndarray:
        s_svd = self.svd_model.score_all_items_for_user(user_id)
        s_knn = self.knn_model.score_all_items_for_user(user_id)
        return np.clip(self.alpha * s_svd + (1.0 - self.alpha) * s_knn, 1.0, 5.0)

    def recommend(self, user_id: str, seen_items: set[str], top_k: int = 10) -> list[tuple[str, float, str]]:
        scores = self.score_all_items_for_user(user_id)
        u = self.knn_model.user_to_idx_.get(user_id)
        rated_items = self.knn_model.R_.getrow(u).indices if u is not None else np.array([], dtype=int)
        rated_vals = self.knn_model.R_.getrow(u).data if u is not None else np.array([], dtype=float)

        order = np.argsort(scores)[::-1]
        recs = []
        for idx in order:
            pid = self.knn_model.items_[idx]
            if pid in seen_items:
                continue
            sc = float(scores[idx])
            anchor_note = ""
            if len(rated_items) > 0:
                sims = self.knn_model.sim_matrix_[idx, rated_items]
                best_pos = int(np.argmax(sims))
                if sims[best_pos] > 0:
                    anchor_pid = self.knn_model.items_[rated_items[best_pos]]
                    anchor_note = f"; neighbors podcast {anchor_pid[:10]}… ({rated_vals[best_pos]:.1f}★)"
            expl = f"Hybrid score {sc:.2f}★ ({int(self.alpha*100)}% SVD latent profile + {int((1-self.alpha)*100)}% Item-KNN{anchor_note})"
            recs.append((pid, sc, expl))
            if len(recs) >= top_k:
                break
        return recs


class RecommenderEvaluator:
    """Computes rating accuracy, Top-K ranking metrics, and beyond-accuracy diagnostics."""

    def __init__(self, train_df: pd.DataFrame, knn_model: ItemKNNRecommender, k: int = 10):
        self.train_df = train_df
        self.knn_model = knn_model
        self.k = int(k)
        self.all_items = knn_model.items_
        self.item_to_idx = knn_model.item_to_idx_
        self.n_items = len(self.all_items)

        # Item popularity probabilities for novelty and ARP
        counts = train_df["podcast_id"].value_counts()
        total_train = float(len(train_df))
        self.item_pop_count = {pid: int(counts.get(pid, 1)) for pid in self.all_items}
        self.item_self_info = {
            pid: float(-np.log2(max(counts.get(pid, 1), 1) / total_train)) for pid in self.all_items
        }
        self.user_seen_train = train_df.groupby("user_id")["podcast_id"].apply(set).to_dict()

    def evaluate_rating_accuracy(self, model, test_df: pd.DataFrame) -> dict[str, float]:
        preds = model.predict_pairs(test_df)
        actual = test_df["rating"].to_numpy(dtype=np.float64)
        rmse = float(np.sqrt(np.mean((actual - preds) ** 2)))
        mae = float(np.mean(np.abs(actual - preds)))
        return {"RMSE": round(rmse, 4), "MAE": round(mae, 4)}

    def evaluate_ranking_and_beyond_accuracy(
        self,
        model,
        test_df: pd.DataFrame,
        eval_users: list[str],
        relevance_threshold: float = 4.0,
    ) -> dict[str, float]:
        # Ground truth relevant items per user in test split
        rel_df = test_df[test_df["rating"] >= relevance_threshold]
        user_rel = rel_df.groupby("user_id")["podcast_id"].apply(set).to_dict()

        precisions, recalls, ndcgs, hits = [], [], [], []
        recommended_union = set()
        rec_counts = {}
        novelties, arps, diversities = [], [], []

        sim_mat = np.maximum(0.0, self.knn_model.sim_matrix_)

        for uid in eval_users:
            seen = self.user_seen_train.get(uid, set())
            recs = model.recommend(uid, seen_items=seen, top_k=self.k)
            rec_ids = [r[0] for r in recs]

            for pid in rec_ids:
                recommended_union.add(pid)
                rec_counts[pid] = rec_counts.get(pid, 0) + 1

            # Beyond-accuracy metrics per list
            novelties.append(np.mean([self.item_self_info.get(pid, 0.0) for pid in rec_ids]))
            arps.append(np.mean([self.item_pop_count.get(pid, 0) for pid in rec_ids]))

            idxs = [self.item_to_idx[pid] for pid in rec_ids if pid in self.item_to_idx]
            if len(idxs) > 1:
                sub_sim = sim_mat[np.ix_(idxs, idxs)]
                triu_vals = sub_sim[np.triu_indices(len(idxs), k=1)]
                diversities.append(float(1.0 - np.mean(triu_vals)))
            else:
                diversities.append(1.0)

            # Ranking accuracy metrics (for users with >= 1 relevant held-out item)
            gt = user_rel.get(uid, set())
            if len(gt) > 0:
                rel_flags = [1.0 if pid in gt else 0.0 for pid in rec_ids]
                n_hit = sum(rel_flags)
                precisions.append(n_hit / self.k)
                recalls.append(n_hit / len(gt))
                hits.append(1.0 if n_hit > 0 else 0.0)

                dcg = sum(rel / np.log2(rank + 2) for rank, rel in enumerate(rel_flags))
                ideal_hits = min(len(gt), self.k)
                idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))
                ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        # Gini index of recommendation frequency across full catalog
        freq = np.zeros(self.n_items, dtype=np.float64)
        for pid, c in rec_counts.items():
            if pid in self.item_to_idx:
                freq[self.item_to_idx[pid]] = c
        freq_sorted = np.sort(freq)
        n = len(freq_sorted)
        if freq_sorted.sum() > 0:
            gini = float((2.0 * np.sum((np.arange(1, n + 1)) * freq_sorted) - (n + 1) * freq_sorted.sum()) / (n * freq_sorted.sum()))
        else:
            gini = 1.0

        return {
            f"Precision@{self.k}": round(float(np.mean(precisions)), 5),
            f"Recall@{self.k}": round(float(np.mean(recalls)), 5),
            f"NDCG@{self.k}": round(float(np.mean(ndcgs)), 5),
            f"HitRate@{self.k}": round(float(np.mean(hits)), 5),
            "CatalogCoverage_%": round(100.0 * len(recommended_union) / self.n_items, 2),
            "IntraListDiversity": round(float(np.mean(diversities)), 4),
            "Novelty_Bits": round(float(np.mean(novelties)), 4),
            "AvgRecPopularity": round(float(np.mean(arps)), 1),
            "GiniIndex": round(gini, 4),
        }
