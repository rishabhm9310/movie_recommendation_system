import numpy as np

def hybrid_recommend(movies, content_sim, liked_ids,
                      cf_sim=None, cf_movie_id_to_idx=None, cf_movie_ids=None,
                      n=10):
    catalog_ids = movies.index.tolist()
    id_to_pos = {mid: i for i, mid in enumerate(catalog_ids)}

    liked_positions = [id_to_pos[mid] for mid in liked_ids if mid in id_to_pos]
    if not liked_positions:
        return []

    content_scores = np.mean(content_sim[liked_positions], axis=0)
    blended = content_scores.copy()

    if cf_sim is not None and cf_movie_id_to_idx is not None:
        liked_cf_idxs = [cf_movie_id_to_idx[mid] for mid in liked_ids if mid in cf_movie_id_to_idx]
        if liked_cf_idxs:
            cf_scores = np.mean(cf_sim[liked_cf_idxs], axis=0)
            for cf_pos, mid in enumerate(cf_movie_ids):
                if mid in id_to_pos:
                    catalog_pos = id_to_pos[mid]
                    # average content + CF where both exist
                    blended[catalog_pos] = 0.5 * content_scores[catalog_pos] + 0.5 * cf_scores[cf_pos]

    ranked = np.argsort(blended)[::-1]
    results = []
    for pos in ranked:
        mid = catalog_ids[pos]
        if mid in liked_ids:
            continue
        results.append((mid, blended[pos]))
        if len(results) >= n:
            break
    return results


if __name__ == "__main__":
    from preprocessing import clean_movies
    from content_based import build_content_model
    from item_item_cf import build_item_item_model

    movies = clean_movies()
    content_sim = build_content_model(movies)
    cf_sim, cf_movie_id_to_idx, cf_movie_ids = build_item_item_model()

    liked_titles = ["Toy Story (1995)", "Aladdin (1992)"]
    liked_ids = movies[movies["title"].isin(liked_titles)]["movie_id"].tolist()

    results = hybrid_recommend(movies, content_sim, liked_ids, cf_sim, cf_movie_id_to_idx, cf_movie_ids, n=10)
    print(f"Because you liked: {liked_titles}\n")
    for mid, score in results:
        print(f"  {movies.loc[mid, 'title']}  (blended score: {score:.3f})")
        