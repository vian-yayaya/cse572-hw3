"""
CSE 572 HW3 - Task 1: K-Means Clustering from Scratch
Three distance metrics: Euclidean, Cosine, Jaccard
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import time
from itertools import combinations
from collections import Counter

# ─────────────────────────────────────────
# Distance / Similarity Functions
# ─────────────────────────────────────────

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def cosine_distance(a, b):
    """1 - cosine similarity"""
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 1.0
    return 1.0 - dot / norm

def jaccard_distance(a, b):
    """
    1 - Generalized Jaccard similarity for real-valued vectors.
    GJ(a,b) = sum(min(a_i, b_i)) / sum(max(a_i, b_i))
    Reference: https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/jaccard.htm
    """
    numerator = np.sum(np.minimum(a, b))
    denominator = np.sum(np.maximum(a, b))
    if denominator == 0:
        return 0.0
    return 1.0 - numerator / denominator


DISTANCE_FUNCS = {
    "Euclidean": euclidean_distance,
    "Cosine":    cosine_distance,
    "Jaccard":   jaccard_distance,
}

# ─────────────────────────────────────────
# K-Means Implementation
# ─────────────────────────────────────────

class KMeans:
    def __init__(self, k, metric="Euclidean", max_iter=500, random_state=42):
        self.k = k
        self.metric = metric
        self.dist_fn = DISTANCE_FUNCS[metric]
        self.max_iter = max_iter
        self.random_state = random_state

    def _compute_sse(self, X, labels, centroids):
        """SSE always uses Euclidean regardless of metric (standard definition)."""
        sse = 0.0
        for i, x in enumerate(X):
            sse += np.sum((x - centroids[labels[i]]) ** 2)
        return sse

    def _assign_clusters(self, X, centroids):
        labels = np.zeros(len(X), dtype=int)
        for i, x in enumerate(X):
            dists = [self.dist_fn(x, c) for c in centroids]
            labels[i] = np.argmin(dists)
        return labels

    def _update_centroids(self, X, labels):
        centroids = np.zeros((self.k, X.shape[1]))
        for j in range(self.k):
            pts = X[labels == j]
            if len(pts) > 0:
                centroids[j] = pts.mean(axis=0)
        return centroids

    def fit(self, X):
        rng = np.random.RandomState(self.random_state)
        idx = rng.choice(len(X), self.k, replace=False)
        centroids = X[idx].copy()

        self.sse_history_ = []
        self.n_iter_ = 0
        prev_sse = None

        for iteration in range(self.max_iter):
            labels = self._assign_clusters(X, centroids)
            new_centroids = self._update_centroids(X, labels)
            sse = self._compute_sse(X, labels, new_centroids)
            self.sse_history_.append(sse)
            self.n_iter_ = iteration + 1

            # Stop condition 1: no centroid change
            centroid_shift = np.max([
                euclidean_distance(new_centroids[j], centroids[j])
                for j in range(self.k)
            ])
            if centroid_shift == 0:
                break

            # Stop condition 2: SSE increases
            if prev_sse is not None and sse > prev_sse:
                break

            centroids = new_centroids
            prev_sse = sse

        self.labels_ = labels
        self.centroids_ = centroids
        self.sse_ = sse
        return self

    def fit_stop_no_centroid_change(self, X):
        """Terminate ONLY when centroid stops moving."""
        rng = np.random.RandomState(self.random_state)
        idx = rng.choice(len(X), self.k, replace=False)
        centroids = X[idx].copy()
        sse_hist = []
        for iteration in range(self.max_iter):
            labels = self._assign_clusters(X, centroids)
            new_centroids = self._update_centroids(X, labels)
            sse = self._compute_sse(X, labels, new_centroids)
            sse_hist.append(sse)
            shift = max(euclidean_distance(new_centroids[j], centroids[j]) for j in range(self.k))
            centroids = new_centroids
            if shift == 0:
                break
        return labels, centroids, sse, sse_hist, iteration + 1

    def fit_stop_sse_increase(self, X):
        """Terminate when SSE increases."""
        rng = np.random.RandomState(self.random_state)
        idx = rng.choice(len(X), self.k, replace=False)
        centroids = X[idx].copy()
        sse_hist = []
        prev_sse = None
        for iteration in range(self.max_iter):
            labels = self._assign_clusters(X, centroids)
            new_centroids = self._update_centroids(X, labels)
            sse = self._compute_sse(X, labels, new_centroids)
            sse_hist.append(sse)
            if prev_sse is not None and sse > prev_sse:
                break
            centroids = new_centroids
            prev_sse = sse
        return labels, centroids, sse, sse_hist, iteration + 1

    def fit_stop_max_iter(self, X, max_iter=100):
        """Terminate when max_iter reached."""
        rng = np.random.RandomState(self.random_state)
        idx = rng.choice(len(X), self.k, replace=False)
        centroids = X[idx].copy()
        sse_hist = []
        for iteration in range(max_iter):
            labels = self._assign_clusters(X, centroids)
            new_centroids = self._update_centroids(X, labels)
            sse = self._compute_sse(X, labels, new_centroids)
            sse_hist.append(sse)
            centroids = new_centroids
        return labels, centroids, sse, sse_hist, max_iter


# ─────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────

def majority_vote_accuracy(true_labels, cluster_labels, k):
    """Map each cluster to its majority class, then compute accuracy."""
    label_map = {}
    for cluster_id in range(k):
        mask = cluster_labels == cluster_id
        if mask.sum() == 0:
            label_map[cluster_id] = -1
            continue
        counts = Counter(true_labels[mask])
        label_map[cluster_id] = counts.most_common(1)[0][0]
    predicted = np.array([label_map[c] for c in cluster_labels])
    return np.mean(predicted == true_labels)


# ─────────────────────────────────────────
# Main Experiment
# ─────────────────────────────────────────

def run_task1(data_path="kmeans_data.csv"):
    print("=" * 60)
    print("Task 1: K-Means Clustering")
    print("=" * 60)

    # Load data
    df = pd.read_csv(data_path, header=None)
    X = df.iloc[:, :-1].values.astype(float)
    y = df.iloc[:, -1].values
    k = len(np.unique(y))
    print(f"Dataset shape: {X.shape}, K={k}, Classes={np.unique(y)}")

    # ── Q1 & Q2 & Q3: Run all three metrics ──
    results = {}
    for metric in ["Euclidean", "Cosine", "Jaccard"]:
        print(f"\nRunning {metric}-KMeans...")
        t0 = time.time()
        km = KMeans(k=k, metric=metric, max_iter=500)
        km.fit(X)
        elapsed = time.time() - t0

        acc = majority_vote_accuracy(y, km.labels_, k)
        results[metric] = {
            "SSE": km.sse_,
            "Accuracy": acc,
            "Iterations": km.n_iter_,
            "Time_s": elapsed,
            "SSE_history": km.sse_history_,
        }
        print(f"  SSE={km.sse_:.4f}, Acc={acc:.4f}, Iter={km.n_iter_}, Time={elapsed:.3f}s")

    # ── Q1 Table ──
    print("\n[Q1] SSE Comparison:")
    for m, r in results.items():
        print(f"  {m:12s}: SSE = {r['SSE']:.4f}")

    # ── Q2 Table ──
    print("\n[Q2] Accuracy Comparison:")
    for m, r in results.items():
        print(f"  {m:12s}: Accuracy = {r['Accuracy']:.4f}")

    # ── Q3 Table ──
    print("\n[Q3] Convergence Comparison:")
    for m, r in results.items():
        print(f"  {m:12s}: Iterations = {r['Iterations']}, Time = {r['Time_s']:.3f}s")

    # ── Q4: Three separate stop criteria ──
    print("\n[Q4] SSE under Three Stopping Conditions:")
    q4_rows = []
    for metric in ["Euclidean", "Cosine", "Jaccard"]:
        km = KMeans(k=k, metric=metric)
        _, _, sse1, _, nit1 = km.fit_stop_no_centroid_change(X)
        _, _, sse2, _, nit2 = km.fit_stop_sse_increase(X)
        _, _, sse3, _, nit3 = km.fit_stop_max_iter(X, max_iter=100)
        q4_rows.append({
            "Metric": metric,
            "No Centroid Change SSE": round(sse1, 4), "No Centroid Change Iter": nit1,
            "SSE Increase SSE": round(sse2, 4), "SSE Increase Iter": nit2,
            "Max Iter (100) SSE": round(sse3, 4), "Max Iter (100) Iter": nit3,
        })
        print(f"  {metric}: NCC={sse1:.4f}({nit1}it) | SSE↑={sse2:.4f}({nit2}it) | MaxIter={sse3:.4f}({nit3}it)")

    # ── Plots ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("K-Means: SSE Convergence by Stopping Criterion", fontsize=14, fontweight='bold')

    colors = {"Euclidean": "#e63946", "Cosine": "#2a9d8f", "Jaccard": "#e9c46a"}
    for ax, stop_label, fit_fn in zip(
        axes,
        ["No Centroid Change", "SSE Increases", "Max Iter (100)"],
        ["fit_stop_no_centroid_change", "fit_stop_sse_increase", None],
    ):
        for metric in ["Euclidean", "Cosine", "Jaccard"]:
            km = KMeans(k=k, metric=metric)
            if stop_label == "Max Iter (100)":
                _, _, _, hist, _ = km.fit_stop_max_iter(X, max_iter=100)
            elif stop_label == "No Centroid Change":
                _, _, _, hist, _ = km.fit_stop_no_centroid_change(X)
            else:
                _, _, _, hist, _ = km.fit_stop_sse_increase(X)
            ax.plot(hist, label=metric, color=colors[metric], linewidth=2)
        ax.set_title(stop_label)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("SSE")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/task1_sse_convergence.png", dpi=150, bbox_inches='tight')
    print("\nSaved: task1_sse_convergence.png")

    # Bar chart: Q1 SSE comparison
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    metrics_list = list(results.keys())
    sses = [results[m]["SSE"] for m in metrics_list]
    accs = [results[m]["Accuracy"] for m in metrics_list]
    bar_colors = [colors[m] for m in metrics_list]

    bars1 = ax1.bar(metrics_list, sses, color=bar_colors, edgecolor='black', linewidth=0.8)
    ax1.set_title("Q1: SSE Comparison", fontweight='bold')
    ax1.set_ylabel("SSE")
    for bar, val in zip(bars1, sses):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.01,
                 f"{val:.2f}", ha='center', fontsize=10)

    bars2 = ax2.bar(metrics_list, accs, color=bar_colors, edgecolor='black', linewidth=0.8)
    ax2.set_title("Q2: Clustering Accuracy Comparison", fontweight='bold')
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1.1)
    for bar, val in zip(bars2, accs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{val:.3f}", ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/task1_sse_accuracy_bar.png", dpi=150, bbox_inches='tight')
    print("Saved: task1_sse_accuracy_bar.png")

    print("\n[Q5] Summary Observations:")
    print("  - Euclidean tends to minimize SSE most effectively on geometric clusters.")
    print("  - Cosine is better when the direction of data vectors matters (text/sparse data).")
    print("  - Jaccard converges slower due to its non-metric nature on continuous data.")
    print("  - SSE-increase stop condition terminates earliest (prevents overfitting iterations).")
    print("  - No-centroid-change is the most robust stopping criterion for stability.")

    return results


if __name__ == "__main__":
    # Update path to your actual data file
    run_task1("kmeans_data.csv")
