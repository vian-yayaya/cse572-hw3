"""
CSE 572 HW3 - Task 2: Recommender Systems
PMF, User-CF, Item-CF with Surprise library
5-fold cross-validation, similarity metric analysis, neighbor count analysis
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from surprise import Dataset, Reader, SVD, KNNBasic
from surprise.model_selection import cross_validate, KFold
from surprise import accuracy
from surprise.model_selection import train_test_split as surprise_split


# ─────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────

def load_data(path="ratings_small.csv"):
    df = pd.read_csv(path)
    # Surprise Reader: rating scale 0.5–5.0 for MovieLens
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(df[["userId", "movieId", "rating"]], reader)
    return data


# ─────────────────────────────────────────
# Q2c & Q2d: Compare PMF, User-CF, Item-CF
# ─────────────────────────────────────────

def run_model_comparison(data):
    """5-fold CV for PMF (SVD), User-CF, Item-CF. Return MAE and RMSE."""
    print("\n" + "=" * 60)
    print("Q2c & Q2d: Model Comparison (5-Fold CV)")
    print("=" * 60)

    models = {
        "PMF (SVD)": SVD(n_factors=100, n_epochs=20, random_state=42),
        "User-CF":   KNNBasic(k=40, sim_options={"name": "cosine", "user_based": True}),
        "Item-CF":   KNNBasic(k=40, sim_options={"name": "cosine", "user_based": False}),
    }

    comparison = {}
    for name, algo in models.items():
        cv_results = cross_validate(algo, data, measures=["MAE", "RMSE"],
                                    cv=5, verbose=False, n_jobs=-1)
        mean_mae  = cv_results["test_mae"].mean()
        mean_rmse = cv_results["test_rmse"].mean()
        std_mae   = cv_results["test_mae"].std()
        std_rmse  = cv_results["test_rmse"].std()
        comparison[name] = {
            "MAE":  mean_mae,  "MAE_std":  std_mae,
            "RMSE": mean_rmse, "RMSE_std": std_rmse,
        }
        print(f"  {name:15s}: MAE={mean_mae:.4f}±{std_mae:.4f}  RMSE={mean_rmse:.4f}±{std_rmse:.4f}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    names = list(comparison.keys())
    palette = ["#264653", "#2a9d8f", "#e9c46a"]

    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        vals  = [comparison[n][metric]     for n in names]
        stds  = [comparison[n][f"{metric}_std"] for n in names]
        bars  = ax.bar(names, vals, yerr=stds, capsize=6,
                       color=palette, edgecolor='black', linewidth=0.8, error_kw={"elinewidth": 1.5})
        ax.set_title(f"Model Comparison — {metric}", fontweight='bold', fontsize=12)
        ax.set_ylabel(metric)
        ax.set_ylim(0, max(vals) * 1.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(stds)*0.5,
                    f"{val:.4f}", ha='center', fontsize=9)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/task2_model_comparison.png", dpi=150, bbox_inches='tight')
    print("Saved: task2_model_comparison.png")
    return comparison


# ─────────────────────────────────────────
# Q2e: Similarity Metric Impact
# ─────────────────────────────────────────

def run_similarity_analysis(data):
    print("\n" + "=" * 60)
    print("Q2e: Similarity Metric Analysis (cosine, msd, pearson)")
    print("=" * 60)

    sim_metrics = ["cosine", "msd", "pearson"]
    results_user = {}
    results_item = {}

    for sim in sim_metrics:
        for cf_type, store in [("user", results_user), ("item", results_item)]:
            user_based = cf_type == "user"
            algo = KNNBasic(k=40, sim_options={"name": sim, "user_based": user_based})
            cv = cross_validate(algo, data, measures=["MAE", "RMSE"], cv=5, verbose=False, n_jobs=-1)
            store[sim] = {
                "MAE":  cv["test_mae"].mean(),
                "RMSE": cv["test_rmse"].mean(),
            }
            print(f"  {cf_type.upper()}-CF | {sim:8s}: MAE={store[sim]['MAE']:.4f}, RMSE={store[sim]['RMSE']:.4f}")

    # Plot
    x = np.arange(len(sim_metrics))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors_ucf = ["#457b9d", "#1d3557", "#a8dadc"]
    colors_icf = ["#e63946", "#c1121f", "#f4a261"]

    for ax, metric in zip(axes, ["RMSE", "MAE"]):
        u_vals = [results_user[s][metric] for s in sim_metrics]
        i_vals = [results_item[s][metric] for s in sim_metrics]
        ax.bar(x - width/2, u_vals, width, label="User-CF", color=colors_ucf, edgecolor='black', linewidth=0.7)
        ax.bar(x + width/2, i_vals, width, label="Item-CF", color=colors_icf, edgecolor='black', linewidth=0.7)
        ax.set_title(f"Similarity Metric Impact — {metric}", fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in sim_metrics])
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/task2_similarity_impact.png", dpi=150, bbox_inches='tight')
    print("Saved: task2_similarity_impact.png")
    return results_user, results_item


# ─────────────────────────────────────────
# Q2f & Q2g: Number of Neighbors Impact
# ─────────────────────────────────────────

def run_neighbor_analysis(data):
    print("\n" + "=" * 60)
    print("Q2f & Q2g: Number of Neighbors (K) Analysis")
    print("=" * 60)

    k_values = [5, 10, 20, 30, 40, 60, 80, 100]
    ucf_rmse, ucf_mae = [], []
    icf_rmse, icf_mae = [], []

    for k in k_values:
        for cf_type, rmse_list, mae_list in [
            ("user", ucf_rmse, ucf_mae),
            ("item", icf_rmse, icf_mae),
        ]:
            algo = KNNBasic(k=k, sim_options={"name": "cosine", "user_based": (cf_type == "user")})
            cv = cross_validate(algo, data, measures=["MAE", "RMSE"], cv=5, verbose=False, n_jobs=-1)
            rmse_list.append(cv["test_rmse"].mean())
            mae_list.append(cv["test_mae"].mean())
        print(f"  K={k:3d}: UCF RMSE={ucf_rmse[-1]:.4f} | ICF RMSE={icf_rmse[-1]:.4f}")

    best_k_ucf = k_values[np.argmin(ucf_rmse)]
    best_k_icf = k_values[np.argmin(icf_rmse)]
    print(f"\n[Q2g] Best K for User-CF: {best_k_ucf} (RMSE={min(ucf_rmse):.4f})")
    print(f"[Q2g] Best K for Item-CF: {best_k_icf} (RMSE={min(icf_rmse):.4f})")
    print(f"[Q2g] Same K? {'Yes' if best_k_ucf == best_k_icf else 'No'}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, metric_label, ucf_vals, icf_vals in [
        (axes[0], "RMSE", ucf_rmse, icf_rmse),
        (axes[1], "MAE",  ucf_mae,  icf_mae),
    ]:
        ax.plot(k_values, ucf_vals, "o-", color="#264653", linewidth=2, markersize=7, label="User-CF")
        ax.plot(k_values, icf_vals, "s-", color="#e63946", linewidth=2, markersize=7, label="Item-CF")

        if metric_label == "RMSE":
            ax.axvline(best_k_ucf, color="#264653", linestyle="--", alpha=0.5, label=f"Best K UCF={best_k_ucf}")
            ax.axvline(best_k_icf, color="#e63946", linestyle="--", alpha=0.5, label=f"Best K ICF={best_k_icf}")

        ax.set_title(f"Number of Neighbors vs {metric_label}", fontweight='bold')
        ax.set_xlabel("K (Number of Neighbors)")
        ax.set_ylabel(metric_label)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("/mnt/user-data/outputs/task2_neighbor_analysis.png", dpi=150, bbox_inches='tight')
    print("Saved: task2_neighbor_analysis.png")

    return best_k_ucf, best_k_icf, ucf_rmse, icf_rmse


# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("Loading ratings_small.csv...")
    data = load_data("ratings_small.csv")

    comparison = run_model_comparison(data)
    results_user, results_item = run_similarity_analysis(data)
    best_k_ucf, best_k_icf, ucf_rmse, icf_rmse = run_neighbor_analysis(data)

    print("\n" + "=" * 60)
    print("All Task 2 analysis complete. Plots saved to outputs/")
    print("=" * 60)
