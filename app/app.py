import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import streamlit as st
from combine_catalogs import load_all_titles
from filters import filter_catalog
from content_based import build_content_model
from item_item_cf import build_item_item_model
from hybrid import hybrid_recommend
from preprocessing import clean_movies

st.set_page_config(page_title="Movie Recommender", layout="centered")
st.title("Movie & Series Recommender")

@st.cache_data
def get_catalog():
    return load_all_titles()

@st.cache_data
def get_hollywood_movies():
    return clean_movies()

@st.cache_resource
def get_content_model(_movies):
    return build_content_model(_movies)

@st.cache_resource
def get_item_item_model():
    return build_item_item_model()

all_titles = get_catalog()
hollywood_movies = get_hollywood_movies()
content_sim = get_content_model(all_titles)
cf_sim, cf_movie_id_to_idx, cf_movie_ids = get_item_item_model()

st.subheader("1. Filter")
col1, col2 = st.columns(2)
with col1:
    source = st.selectbox("Industry", ["All", "Hollywood", "Bollywood"])
with col2:
    media_type = st.selectbox("Type", ["All", "Movies", "Series"])

source_val = None if source == "All" else source.lower()
media_val = None if media_type == "All" else ("movie" if media_type == "Movies" else "series")

catalog = filter_catalog(all_titles, source=source_val, media_type=media_val)

st.subheader("2. Browse & pick what you like")
liked_titles = st.multiselect(
    f"Pick 1 or more (from {len(catalog)} matching titles)",
    sorted(catalog["title"].unique()),
)

st.subheader("3. Recommend")
if st.button("Get Recommendations"):
    if not liked_titles:
        st.warning("Pick at least one title first.")
    else:
        liked_ids = catalog[catalog["title"].isin(liked_titles)]["movie_id"].tolist()

        # only Hollywood movies have CF coverage (rating data)
        results = hybrid_recommend(
            all_titles, content_sim, liked_ids,
            cf_sim, cf_movie_id_to_idx, cf_movie_ids,
            n=10,
        )

        rows = []
        for mid, score in results:
            row = all_titles.loc[mid]
            rows.append({
                "title": row["title"],
                "genres": row["genres"],
                "source": row["source"],
                "type": row["media_type"],
                "score": round(float(score), 3),
            })
        st.table(rows)