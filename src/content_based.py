from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import clean_movies

def build_content_model(movies):
    tfidf = TfidfVectorizer()
    matrix = tfidf.fit_transform(movies["genres"])
    sim = cosine_similarity(matrix)
    return sim

def recommend_similar(movies, sim, title, n=10):
    idx = movies.index[movies["title"] == title]
    if len(idx) == 0:
        return None
    idx = idx[0]
    pos = movies.index.get_loc(idx)

    scores = list(enumerate(sim[pos]))
    scores = [s for s in scores if s[0] != pos]  # exclude the movie itself
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[:n]

    result_idx = [movies.index[i] for i, _ in scores]
    return movies.loc[result_idx]

if __name__ == "__main__":
    from combine_catalogs import load_all_titles
    movies = load_all_titles()
    sim = build_content_model(movies)

    results = recommend_similar(movies, sim, "Toy Story (1995)")
    print("Movies similar to Toy Story (1995):\n")
    print(results[["title", "genres", "source", "media_type"]])
