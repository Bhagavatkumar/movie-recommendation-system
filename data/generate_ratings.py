import csv
import random

random.seed(42)

# giving each user a "taste" so ratings aren't pure random - makes collaborative filtering
# actually mean something instead of just noise
action_scifi_fans = [101, 102, 103, 104, 105]
drama_lovers = [106, 107, 108, 109, 110]
bollywood_fans = [111, 112, 113, 114, 115]
family_animation = [116, 117, 118, 119, 120]

genre_map = {
    1: "Action", 2: "Action", 3: "Action", 7: "Action", 21: "Action", 22: "Action",
    4: "Drama", 5: "Drama", 6: "Drama", 8: "Drama", 9: "Drama", 10: "Drama", 28: "Drama", 29: "Drama", 30: "Drama",
    11: "Bollywood", 12: "Bollywood", 13: "Bollywood", 14: "Bollywood", 15: "Bollywood",
    16: "Bollywood", 17: "Bollywood", 18: "Bollywood", 19: "Bollywood", 20: "Bollywood",
    23: "Family", 24: "Family", 25: "Family", 26: "Drama", 27: "Drama",
}

rows = []

def add_ratings(users, preferred_tag, all_movie_ids):
    for uid in users:
        # each user rates 10-15 random movies
        movies_rated = random.sample(all_movie_ids, random.randint(10, 15))
        for mid in movies_rated:
            base = 4 if genre_map.get(mid) == preferred_tag else 2
            # add some natural noise so it's not too clean
            rating = base + random.choice([-1, 0, 0, 1])
            rating = max(1, min(5, rating))
            rows.append([uid, mid, rating])

all_ids = list(range(1, 31))

add_ratings(action_scifi_fans, "Action", all_ids)
add_ratings(drama_lovers, "Drama", all_ids)
add_ratings(bollywood_fans, "Bollywood", all_ids)
add_ratings(family_animation, "Family", all_ids)

with open("ratings.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["user_id", "movie_id", "rating"])
    writer.writerows(rows)

print(f"Generated {len(rows)} ratings for {len(action_scifi_fans+drama_lovers+bollywood_fans+family_animation)} users")
