import pandas as pd

def clean_movies():
    df = pd.read_csv("data/movies_hollywood.csv", sep="\t", encoding="latin-1")
    n_before = len(df)

    df = df.dropna(subset=["title", "genres"])
    n_after_na = len(df)

    df = df.drop_duplicates(subset=["title"])
    n_after_dedup = len(df)

    # normalize genre separator for later TF-IDF use
    df["genres"] = df["genres"].str.replace("|", " ", regex=False)

    # extract year from title, e.g. "Jumanji (1995)" -> 1995
    df["year"] = df["title"].str.extract(r"\((\d{4})\)$").astype("Int64")

    # CRITICAL: index by movie_id explicitly, not row position
    df = df.set_index("movie_id", drop=False)

    print(f"[movies] before: {n_before}, after na-drop: {n_after_na}, after dedup: {n_after_dedup}")
    return df


def clean_ratings():
    df = pd.read_csv("data/ratings_hollywood.csv", sep="\t")
    n_before = len(df)

    df = df[["user_id", "movie_id", "rating", "timestamp"]].dropna()
    n_after_na = len(df)

    df = df[(df["rating"] >= 1) & (df["rating"] <= 5)]
    n_after_range = len(df)

    df = df.drop_duplicates(subset=["user_id", "movie_id"])
    n_after_dedup = len(df)

    print(f"[ratings] before: {n_before}, after na-drop: {n_after_na}, after range-check: {n_after_range}, after dedup: {n_after_dedup}")
    return df


def clean_bollywood():
    df = pd.read_csv("data/bollywood_movies.csv")
    n_before = len(df)

    df = df.dropna(subset=["movie_name", "genre"]).copy()
    n_after_na = len(df)

    df["genres"] = df["genre"].str.replace(", ", " ", regex=False)

    # fill missing years BEFORE building title string -- NaN silently
    # breaks string concatenation in newer pandas versions
    year_display = df["year"].fillna("Unknown").astype(str)
    df["title"] = df["movie_name"] + " (" + year_display + ")"
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    print(f"[bollywood] before: {n_before}, after na-drop: {n_after_na}")
    return df


def clean_netflix_series():
    df = pd.read_csv("data/netflix_titles.csv")
    df = df[df["type"] == "TV Show"].copy()
    n_before = len(df)

    df = df.dropna(subset=["title", "listed_in"])
    n_after_na = len(df)

    df["genres"] = df["listed_in"].str.replace(", ", " ", regex=False)

    print(f"[netflix series] before: {n_before}, after na-drop: {n_after_na}")
    return df


if __name__ == "__main__":
    movies = clean_movies()
    ratings = clean_ratings()
    bollywood = clean_bollywood()
    series = clean_netflix_series()