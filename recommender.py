"""
Hybrid Movie Recommendation System
Combines content-based filtering (genre similarity) with collaborative
filtering (user rating patterns) to suggest movies.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommender:
    def __init__(self, movies_path="data/movies.csv", ratings_path="data/ratings.csv"):
        self.movies = pd.read_csv(movies_path)
        self.ratings = pd.read_csv(ratings_path)

        self.movie_similarity = None
        self.user_item_matrix = None
        self.user_similarity = None

        self._build_content_model()
        self._build_collaborative_model()

    # ------------------------------------------------------------------
    # CONTENT-BASED PART
    # ------------------------------------------------------------------
    def _build_content_model(self):
        # genres are pipe-separated like "Action|Sci-Fi" - swap the pipe for
        # a space so TfidfVectorizer treats each genre as a separate token
        genre_text = self.movies["genres"].str.replace("|", " ", regex=False)

        tfidf = TfidfVectorizer()
        genre_matrix = tfidf.fit_transform(genre_text)

        self.movie_similarity = cosine_similarity(genre_matrix)

    def get_similar_movies(self, movie_id, top_n=5):
        idx = self.movies.index[self.movies["movie_id"] == movie_id]
        if len(idx) == 0:
            return pd.DataFrame()
        idx = idx[0]

        scores = list(enumerate(self.movie_similarity[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = scores[1:top_n + 1]  # skip index 0, it's the movie itself

        movie_indices = [i for i, _ in scores]
        result = self.movies.iloc[movie_indices].copy()
        result["content_score"] = [s for _, s in scores]
        return result

    # ------------------------------------------------------------------
    # COLLABORATIVE FILTERING PART
    # ------------------------------------------------------------------
    def _build_collaborative_model(self):
        self.user_item_matrix = self.ratings.pivot_table(
            index="user_id", columns="movie_id", values="rating"
        ).fillna(0)

        self.user_similarity = cosine_similarity(self.user_item_matrix)
        self.user_similarity = pd.DataFrame(
            self.user_similarity,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index,
        )

    def get_collaborative_scores(self, user_id, top_n=5):
        if user_id not in self.user_item_matrix.index:
            return pd.DataFrame()

        # find the 3 users most similar to this one (excluding themselves)
        similar_users = self.user_similarity[user_id].drop(user_id).sort_values(ascending=False)
        top_similar = similar_users.head(3)

        # movies this user hasn't rated yet
        user_ratings = self.user_item_matrix.loc[user_id]
        unrated_movies = user_ratings[user_ratings == 0].index

        predicted_scores = {}
        for movie_id in unrated_movies:
            weighted_sum = 0
            similarity_sum = 0
            for other_user, sim_score in top_similar.items():
                other_rating = self.user_item_matrix.loc[other_user, movie_id]
                if other_rating > 0:
                    weighted_sum += sim_score * other_rating
                    similarity_sum += sim_score

            if similarity_sum > 0:
                predicted_scores[movie_id] = weighted_sum / similarity_sum

        if not predicted_scores:
            return pd.DataFrame()

        scores_series = pd.Series(predicted_scores).sort_values(ascending=False).head(top_n)
        result = self.movies[self.movies["movie_id"].isin(scores_series.index)].copy()
        result["collab_score"] = result["movie_id"].map(scores_series)
        return result.sort_values("collab_score", ascending=False)

    # ------------------------------------------------------------------
    # HYBRID PART - this is what ties both approaches together
    # ------------------------------------------------------------------
    def recommend(self, user_id, liked_movie_id=None, top_n=5, content_weight=0.5):
        """
        Suggests movies for a user by blending:
        - content-based score (similar to a movie they liked)
        - collaborative score (based on similar users' ratings)

        If the user is new (no ratings yet) or didn't specify a liked movie,
        it falls back to whichever signal is available.
        """
        collab_weight = 1 - content_weight

        content_df = pd.DataFrame()
        if liked_movie_id is not None:
            content_df = self.get_similar_movies(liked_movie_id, top_n=10)

        collab_df = self.get_collaborative_scores(user_id, top_n=10)

        # normalize collab scores to 0-1 range so it's comparable with content_score (already 0-1)
        if not collab_df.empty:
            max_score = collab_df["collab_score"].max()
            if max_score > 0:
                collab_df["collab_score"] = collab_df["collab_score"] / max_score

        if content_df.empty and collab_df.empty:
            return self._popular_fallback(top_n)

        if content_df.empty:
            final = collab_df.copy()
            final["final_score"] = final["collab_score"]
        elif collab_df.empty:
            final = content_df.copy()
            final["final_score"] = final["content_score"]
        else:
            merged = pd.merge(
                content_df[["movie_id", "title", "genres", "content_score"]],
                collab_df[["movie_id", "collab_score"]],
                on="movie_id",
                how="outer",
            )
            merged["content_score"] = merged["content_score"].fillna(0)
            merged["collab_score"] = merged["collab_score"].fillna(0)
            merged["final_score"] = (
                content_weight * merged["content_score"] + collab_weight * merged["collab_score"]
            )
            # title/genres can be missing for rows that only came from collab_df
            missing_info = merged["title"].isna()
            if missing_info.any():
                lookup = self.movies.set_index("movie_id")
                merged.loc[missing_info, "title"] = merged.loc[missing_info, "movie_id"].map(lookup["title"])
                merged.loc[missing_info, "genres"] = merged.loc[missing_info, "movie_id"].map(lookup["genres"])
            final = merged

        return final.sort_values("final_score", ascending=False).head(top_n)

    def _popular_fallback(self, top_n):
        # for a brand new user with nothing to go on, just show highest-rated movies overall
        avg_ratings = self.ratings.groupby("movie_id")["rating"].mean().sort_values(ascending=False)
        top_ids = avg_ratings.head(top_n).index
        result = self.movies[self.movies["movie_id"].isin(top_ids)].copy()
        result["final_score"] = result["movie_id"].map(avg_ratings)
        return result.sort_values("final_score", ascending=False)
