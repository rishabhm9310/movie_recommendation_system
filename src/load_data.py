import pandas as pd

def load_movies():
    df = pd.read_csv("data/movies_hollywood.csv", sep="\t", encoding="latin-1")
    return df

def load_ratings():
    df = pd.read_csv("data/ratings_hollywood.csv", sep="\t")
    return df

def load_bollywood():
    df = pd.read_csv("data/bollywood_movies.csv")
    return df

def load_netflix():
    df = pd.read_csv("data/netflix_titles.csv")
    df = df[df["type"] == "TV Show"]  # web series only
    return df

if __name__ == "__main__":
    print(load_movies().shape)
    print(load_ratings().shape)
    print(load_bollywood().shape)
    print(load_netflix().shape)