import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict
from surprise import SVD, BaselineOnly, Dataset, Reader, accuracy
from surprise.model_selection import train_test_split
from preprocessing import clean_ratings

os.makedirs("outputs/evaluation", exist_ok=True)


def get_train_test():
    ratings = clean_ratings()
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[["user_id", "movie_id", "rating"]], reader)
    return train_test_split(data, test_size=0.2, random_state=42)


def compare_baseline_vs_svd(trainset, testset):
    # Baseline: predicts using global average + user/item bias only -- NO learned taste vectors
    baseline = BaselineOnly()
    baseline.fit(trainset)
    baseline_rmse = accuracy.rmse(baseline.test(testset), verbose=False)

    # SVD: your real model, with learned latent factors
    svd = SVD(n_factors=50, random_state=42)
    svd.fit(trainset)
    svd_preds = svd.test(testset)
    svd_rmse = accuracy.rmse(svd_preds, verbose=False)

    plt.figure(figsize=(5, 4))
    bars = plt.bar(["Baseline", "SVD"], [baseline_rmse, svd_rmse], color=["#C44E52", "#55A868"])
    plt.ylabel("RMSE (lower is better)")
    plt.title("Baseline vs SVD")
    for bar, val in zip(bars, [baseline_rmse, svd_rmse]):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig("outputs/evaluation/baseline_vs_svd.png")
    plt.close()

    print(f"Baseline RMSE: {baseline_rmse:.4f}")
    print(f"SVD RMSE:      {svd_rmse:.4f}")
    improvement = (baseline_rmse - svd_rmse) / baseline_rmse * 100
    print(f"SVD improves on baseline by {improvement:.1f}%")

    return svd_preds


def precision_recall_at_k(predictions, k=10, threshold=4.0):
    """
    For each user: look at their top-K predicted movies.
    Precision@K = of those K, what fraction did the user actually rate >= threshold?
    Recall@K = of ALL movies the user actually liked, what fraction did we catch in the top K?
    """
    user_est_true = defaultdict(list)
    for pred in predictions:
        user_est_true[pred.uid].append((pred.est, pred.r_ui))

    precisions, recalls = {}, {}
    for uid, ratings in user_est_true.items():
        ratings.sort(key=lambda x: x[0], reverse=True)  # sort by predicted rating, descending
        n_rel = sum(true_r >= threshold for (_, true_r) in ratings)
        n_rec_k = sum(est >= threshold for (est, _) in ratings[:k])
        n_rel_and_rec_k = sum(
            (true_r >= threshold) for (est, true_r) in ratings[:k] if est >= threshold
        )
        precisions[uid] = n_rel_and_rec_k / n_rec_k if n_rec_k != 0 else 0
        recalls[uid] = n_rel_and_rec_k / n_rel if n_rel != 0 else 0

    avg_precision = sum(precisions.values()) / len(precisions)
    avg_recall = sum(recalls.values()) / len(recalls)

    plt.figure(figsize=(5, 4))
    bars = plt.bar(["Precision@10", "Recall@10"], [avg_precision, avg_recall], color=["#8172B2", "#DD8452"])
    plt.ylim(0, 1)
    plt.title(f"Ranking Quality (threshold: rating >= {threshold})")
    for bar, val in zip(bars, [avg_precision, avg_recall]):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.1%}", ha="center")
    plt.tight_layout()
    plt.savefig("outputs/evaluation/precision_recall_at_k.png")
    plt.close()

    print(f"Precision@{k}: {avg_precision:.1%}")
    print(f"Recall@{k}:    {avg_recall:.1%}")
    return avg_precision, avg_recall


if __name__ == "__main__":
    trainset, testset = get_train_test()
    svd_preds = compare_baseline_vs_svd(trainset, testset)
    precision_recall_at_k(svd_preds, k=10, threshold=4.0)