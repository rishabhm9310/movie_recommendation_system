import os
import json
import joblib
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import train_test_split
from preprocessing import clean_ratings

os.makedirs("models", exist_ok=True)

def train_and_save_svd():
    ratings = clean_ratings()

    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[["user_id", "movie_id", "rating"]], reader)
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    model = SVD(n_factors=50, random_state=42)
    model.fit(trainset)  # <-- the actual training step

    preds = model.test(testset)
    rmse = accuracy.rmse(preds)
    mae = accuracy.mae(preds)

    joblib.dump(model, "models/svd_model.pkl")

    metrics = {"rmse": round(rmse, 4), "mae": round(mae, 4), "n_ratings": len(ratings)}
    with open("models/svd_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print("Saved model -> models/svd_model.pkl")
    return model, rmse, mae

if __name__ == "__main__":
    train_and_save_svd()