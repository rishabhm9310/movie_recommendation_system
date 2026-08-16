# Movie & Series Recommender

A hybrid recommendation system covering Hollywood movies, Bollywood movies,
and web series (Indian + international), built on MovieLens 1M ratings plus
two supplementary metadata datasets.

## Datasets
- **MovieLens 1M** (`movies_hollywood.csv`, `ratings_hollywood.csv`) — 3,883 Hollywood
  movies, 1,000,209 real user ratings from 6,040 users. The only dataset with rating
  history, so it's the only one usable for collaborative filtering.
- **Bollywood movies** (`bollywood_movies.csv`) — 2,199 titles, 1951-2023, genre/year
  metadata only, no ratings.
- **Netflix titles** (`netflix_titles.csv`) — filtered to `type == "TV Show"` for web
  series: 1,969 total (55 tagged Indian by country field), genre/year metadata only.

## Project structure
```
data/                   raw CSV files
src/
  preprocessing.py       cleaning logic for all 4 raw files, logs before/after counts
  eda.py                 exploratory analysis, saves plots to outputs/eda/
  train_model.py         trains + saves the SVD model to models/svd_model.pkl
  evaluate.py             baseline comparison, Precision@K/Recall@K -> outputs/evaluation/
  content_based.py       TF-IDF genre similarity (content-based filtering)
  item_item_cf.py         adjusted-cosine item-item collaborative filtering
  hybrid.py               blends content-based + item-item CF scores
  combine_catalogs.py     merges Hollywood + Bollywood + series into one catalog
  filters.py              source/media_type filtering helpers
app/
  app.py                  Streamlit UI: filter -> browse -> pick liked -> hybrid recommend
models/                  saved trained model + metrics
outputs/eda/             EDA plots
outputs/evaluation/      evaluation plots
```

## Setup
```
pip install -r requirements.txt
```

## Run order (full pipeline)
```
cd src
python preprocessing.py       # cleaning log for all 4 datasets
python eda.py                  # generates plots in outputs/eda/
python train_model.py          # trains + saves SVD
python evaluate.py             # baseline comparison + Precision@K/Recall@K
python content_based.py        # test content-based similarity
python item_item_cf.py         # test item-item CF
python combine_catalogs.py     # merge all 3 catalogs into one
python filters.py              # test source/type filtering
python hybrid.py               # test hybrid blending

cd ../app
python -m streamlit run app.py
```

## ML models
| Model | Type | Coverage |
|---|---|---|
| **SVD** (matrix factorization) | Trained, saved as `.pkl` | Hollywood only (needs ratings) |
| **Item-item CF** (adjusted cosine) | Computed similarity | Hollywood only (needs ratings) |
| **Content-based** (TF-IDF + cosine) | Computed similarity | All 3 catalogs |
| **Hybrid** | Blend of content + CF | All 3 catalogs (CF only applied where available) |

## Results
- SVD: RMSE 0.8706, MAE 0.6839 (20% held-out test set)
- SVD improves ~4.2% over a baseline (predict user's average rating)
- Precision@10: 76.0%, Recall@10: 35.4% (relevance threshold: rating >= 4)

## Known limitations
- Only Hollywood/MovieLens titles have rating data, so SVD and item-item CF only
  apply there. Bollywood and series recommendations rely on content-based (genre)
  similarity alone.
- Genre-only content similarity can rank obscure exact-genre matches above
  well-known titles (a documented issue called popularity bias) — not fully
  corrected in this version.
- No runtime, poster images, or plot-description similarity — genre text only.

## Next steps
- Weight recommendations by popularity/rating count to reduce popularity bias
- Add plot-description-based similarity (TF-IDF on `overview`/`description` fields,
  both Bollywood and Netflix datasets already have this column, unused so far)
- Cold-start via "rate a few titles" onboarding flow
