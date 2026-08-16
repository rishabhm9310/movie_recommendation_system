import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from preprocessing import clean_movies, clean_ratings, clean_bollywood, clean_netflix_series

os.makedirs("outputs/eda", exist_ok=True)

def run_eda():
    movies = clean_movies()
    ratings = clean_ratings()
    bollywood = clean_bollywood()
    series = clean_netflix_series()

    print("\n=== Overview ===")
    print(f"Hollywood movies: {len(movies)}")
    print(f"Bollywood movies: {len(bollywood)}")
    print(f"Web series: {len(series)}")
    print(f"Total ratings: {len(ratings)}")
    print(f"Unique users: {ratings['user_id'].nunique()}")

    n_users = ratings["user_id"].nunique()
    n_movies = len(movies)
    sparsity = 1 - (len(ratings) / (n_users * n_movies))
    print(f"Sparsity: {sparsity:.4%}")

    # 1. Rating distribution
    plt.figure(figsize=(6, 4))
    ratings["rating"].value_counts().sort_index().plot(kind="bar", color="#4C72B0")
    plt.title("Rating Distribution")
    plt.xlabel("Rating"); plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("outputs/eda/rating_distribution.png")
    plt.close()

    # 2. Ratings per user
    per_user = ratings.groupby("user_id").size()
    plt.figure(figsize=(6, 4))
    plt.hist(per_user, bins=50, color="#55A868")
    plt.title("Ratings per User")
    plt.xlabel("Number of ratings"); plt.ylabel("Number of users")
    plt.tight_layout()
    plt.savefig("outputs/eda/ratings_per_user.png")
    plt.close()
    print(f"Median ratings/user: {per_user.median():.0f}")

    # 3. Genre frequency (Hollywood)
    genre_counts = movies["genres"].str.split().explode().value_counts()
    plt.figure(figsize=(7, 5))
    genre_counts.plot(kind="barh", color="#8172B2")
    plt.title("Genre Frequency (Hollywood)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig("outputs/eda/genre_frequency.png")
    plt.close()

    # 4. Movies vs series vs bollywood by year
    plt.figure(figsize=(8, 4))
    movies["year"].value_counts().sort_index().plot(label="Hollywood movies")
    bollywood["year"].value_counts().sort_index().plot(label="Bollywood movies")
    plt.title("Titles per Year")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/eda/titles_per_year.png")
    plt.close()

    print(f"\nSaved plots to outputs/eda/")

if __name__ == "__main__":
    run_eda()