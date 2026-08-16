import pandas as pd
from preprocessing import clean_movies, clean_bollywood, clean_netflix_series

def load_all_titles():
    # --- Hollywood movies ---
    hollywood = clean_movies().reset_index(drop=True)
    hollywood = hollywood[["movie_id", "title", "genres", "year"]].copy()
    hollywood["source"] = "hollywood"
    hollywood["media_type"] = "movie"

    # --- Bollywood movies ---
    bollywood = clean_bollywood().copy()
    bollywood["movie_id"] = range(200000, 200000 + len(bollywood))  # unique ID range, no collision
    bollywood = bollywood[["movie_id", "title", "genres", "year"]].copy()
    bollywood["source"] = "bollywood"
    bollywood["media_type"] = "movie"

    # --- Web series (from Netflix titles, both Indian + international) ---
    series = clean_netflix_series().copy()
    series["movie_id"] = range(300000, 300000 + len(series))  # separate ID range
    series["title"] = series["title"] + " (" + series["release_year"].astype(str) + ")"
    series["year"] = pd.to_numeric(series["release_year"], errors="coerce").astype("Int64")
    series["source"] = series["country"].fillna("").apply(
        lambda c: "bollywood" if "India" in c else "hollywood"
    )
    series = series[["movie_id", "title", "genres", "year", "source"]].copy()
    series["media_type"] = "series"

    # --- Combine everything into one catalog ---
    combined = pd.concat([hollywood, bollywood, series], ignore_index=True)
    combined = combined.set_index(combined["movie_id"], drop=False)  # index by movie_id, not row position

    return combined


if __name__ == "__main__":
    all_titles = load_all_titles()
    print("Total titles:", len(all_titles))
    print(all_titles.groupby(["source", "media_type"]).size())
    print()
    print(all_titles.sample(5)[["title", "genres", "year", "source", "media_type"]])
    