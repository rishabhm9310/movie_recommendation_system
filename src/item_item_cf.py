import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import clean_ratings, clean_movies

def build_item_item_model():
    ratings = clean_ratings().copy()

    # Adjusted cosine similarity: subtract each user's average rating first.
    # This corrects for users who rate everything high/low, and gives much
    # better results than raw cosine similarity on ratings.
    user_means = ratings.groupby("user_id")["rating"].transform("mean")
    ratings["rating_centered"] = ratings["rating"] - user_means

    movie_ids = sorted(ratings["movie_id"].unique())
    movie_id_to_idx = {mid: i for i, mid in enumerate(movie_ids)}

    user_ids = sorted(ratings["user_id"].unique())
    user_id_to_idx = {uid: i for i, uid in enumerate(user_ids)}

    rows = ratings["movie_id"].map(movie_id_to_idx)
    cols = ratings["user_id"].map(user_id_to_idx)
    data = ratings["rating_centered"].values

    matrix = csr_matrix((data, (rows, cols)), shape=(len(movie_ids), len(user_ids)))
    sim = cosine_similarity(matrix)  # movie x movie similarity, based on rating PATTERNS

    return sim, movie_id_to_idx, movie_ids


def recommend_from_liked_movies(sim, movie_id_to_idx, movie_ids, liked_movie_ids, n=10):
    liked_idxs = [movie_id_to_idx[mid] for mid in liked_movie_ids if mid in movie_id_to_idx]
    if not liked_idxs:
        return []

    scores = np.mean(sim[liked_idxs], axis=0)  # average similarity across all liked movies
    ranked = np.argsort(scores)[::-1]

    results = []
    for idx in ranked:
        mid = movie_ids[idx]
        if mid in liked_movie_ids:
            continue
        results.append((mid, scores[idx]))
        if len(results) >= n:
            break
    return results


if __name__ == "__main__":
    sim, movie_id_to_idx, movie_ids = build_item_item_model()
    movies = clean_movies()

    liked_titles = ["Star Wars: Episode IV - A New Hope (1977)", "Star Wars: Episode V - The Empire Strikes Back (1980)"]
    liked_ids = movies[movies["title"].isin(liked_titles)]["movie_id"].tolist()

    results = recommend_from_liked_movies(sim, movie_id_to_idx, movie_ids, liked_ids, n=8)
    print(f"Because you liked: {liked_titles}\n")
    for mid, score in results:
        print(f"  {movies.loc[mid, 'title']}  (similarity: {score:.3f})")
        