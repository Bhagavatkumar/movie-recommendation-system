# Movie Recommendation System

A hybrid movie recommendation system that suggests movies to a user by combining:

1. **Content-based filtering** - recommends movies with similar genres to a movie the user already liked, using TF-IDF + cosine similarity.
2. **Collaborative filtering** - recommends movies based on what similar users (by rating pattern) have rated highly.

The final recommendation blends both scores, so it works for existing users (who have a rating history) as well as new users (cold start, falls back to popularity).

## Project Structure

```
movie-recommender/
│
├── data/
│   ├── movies.csv              # movie catalogue with genres
│   ├── ratings.csv             # sample user ratings
│   └── generate_ratings.py     # script used to generate the sample ratings
│
├── recommender.py               # core recommendation engine
├── main.py                      # CLI to try it out
├── requirements.txt
└── README.md
```

## How it works

- **Content-based part**: genres for each movie (e.g. `Action|Sci-Fi`) are converted into TF-IDF vectors, then cosine similarity is used to find movies with the closest genre profile.
- **Collaborative part**: builds a user-item ratings matrix, finds the top 3 most similar users to the target user (cosine similarity on rating vectors), and predicts scores for unrated movies as a similarity-weighted average of those users' ratings.
- **Hybrid part**: both scores are normalized to a 0-1 range and combined using a configurable weight (default 50/50).

## Setup

```bash
pip install -r requirements.txt
python main.py
```

## Example usage

```python
from recommender import MovieRecommender

engine = MovieRecommender()

# recommend based on a user's rating history + a movie they liked
recommendations = engine.recommend(user_id=101, liked_movie_id=7, top_n=5)
print(recommendations)
```

## Notes

This project originally started as a Data Science & AI/ML internship project (Google Colab), built with Pandas, NumPy and Scikit-learn. This version restructures it into a proper standalone Python project.
