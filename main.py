"""
Simple CLI to try out the movie recommender.
Run: python main.py
"""

from recommender import MovieRecommender


def print_movies(df, score_col=None):
    if df.empty:
        print("  No recommendations found.\n")
        return
    for _, row in df.iterrows():
        line = f"  - {row['title']} ({row['genres']})"
        if score_col and score_col in row:
            line += f"  [score: {row[score_col]:.2f}]"
        print(line)
    print()


def main():
    print("Loading movie data and building recommender...\n")
    engine = MovieRecommender()

    print("All available movies:")
    for _, row in engine.movies.iterrows():
        print(f"  {row['movie_id']}. {row['title']} ({row['genres']})")

    print("\n--- Existing user recommendation ---")
    user_id = 101  # this user is one of our action/sci-fi fans from the sample data
    liked_movie = 7  # The Matrix
    print(f"Recommendations for user {user_id}, who liked 'The Matrix':")
    result = engine.recommend(user_id=user_id, liked_movie_id=liked_movie, top_n=5)
    print_movies(result, score_col="final_score")

    print("--- New user (cold start) recommendation ---")
    print("Recommendations for a brand new user with no history:")
    result_new = engine.recommend(user_id=999, liked_movie_id=None, top_n=5)
    print_movies(result_new, score_col="final_score")

    print("--- Content-based only (movies similar to Inception) ---")
    similar = engine.get_similar_movies(movie_id=2, top_n=5)
    print_movies(similar, score_col="content_score")


if __name__ == "__main__":
    main()
