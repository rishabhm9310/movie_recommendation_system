def filter_catalog(movies, source=None, media_type=None):
    """
    source: 'hollywood', 'bollywood', or None (=all)
    media_type: 'movie', 'series', or None (=all)
    """
    df = movies
    if source:
        df = df[df["source"] == source]
    if media_type:
        df = df[df["media_type"] == media_type]
    return df


if __name__ == "__main__":
    from combine_catalogs import load_all_titles
    movies = load_all_titles()

    print("Bollywood movies only:", len(filter_catalog(movies, source="bollywood", media_type="movie")))
    print("All series:", len(filter_catalog(movies, media_type="series")))
    print("Indian series:", len(filter_catalog(movies, source="bollywood", media_type="series")))