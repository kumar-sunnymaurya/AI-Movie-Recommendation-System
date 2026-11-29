
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv


# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("TMDB_API_KEY")

if not API_KEY:
    raise ValueError(
        "TMDB API Key not found. Add TMDB_API_KEY to your .env file."
    )


# ---------------- LOAD DATASETS ----------------

print("Loading movie datasets...")

movies = pd.read_csv(DATA_DIR / "tmdb_5000_movies.csv")
credits = pd.read_csv(DATA_DIR / "tmdb_5000_credits.csv")

df = movies.merge(
    credits,
    left_on="id",
    right_on="movie_id",
    suffixes=("", "_credits")
)

df = df[
    [
        "id",
        "title",
        "genres",
        "keywords",
        "overview",
        "vote_average",
        "popularity"
    ]
].copy()

df = df.dropna(subset=["title", "overview"])
df = df.drop_duplicates(subset=["id"])

# Select 500 popular movies
df = df.sort_values(
    by="popularity",
    ascending=False
).head(500).reset_index(drop=True)

df["description"] = df["overview"].fillna("")
df["poster_url"] = ""


# ---------------- FETCH POSTERS ----------------

session = requests.Session()
session.headers.update({
    "Accept": "application/json"
})

total = len(df)
success = 0
failed = 0

print(f"\nFetching posters for {total} movies...\n")

for position, row in df.iterrows():

    movie_id = int(row["id"])
    url = f"https://api.themoviedb.org/3/movie/{movie_id}"

    for attempt in range(3):

        try:
            response = session.get(
                url,
                params={"api_key": API_KEY},
                timeout=20
            )

            if response.status_code == 429:
                wait_time = int(
                    response.headers.get("Retry-After", 2)
                )
                print(f"Rate limited. Waiting {wait_time} seconds...")
                time.sleep(wait_time)
                continue

            response.raise_for_status()

            data = response.json()
            poster_path = data.get("poster_path")

            if poster_path:
                df.at[position, "poster_url"] = (
                    "https://image.tmdb.org/t/p/w500"
                    + poster_path
                )
                success += 1

            break

        except requests.exceptions.RequestException as error:

            if attempt == 2:
                failed += 1
                print(f"Failed: {row['title']} - {error}")
            else:
                time.sleep(2 * (attempt + 1))

    if (position + 1) % 25 == 0:
        print(
            f"Processed {position + 1}/{total} | "
            f"Posters found: {success} | Failed: {failed}"
        )

    time.sleep(0.1)


# ---------------- SAVE DATASET ----------------

output_path = DATA_DIR / "movies_500.csv"

df.to_csv(output_path, index=False)

print("\n================================")
print("DATASET CREATED SUCCESSFULLY")
print("================================")
print("Total movies:", len(df))
print("Posters found:", success)
print("Failed requests:", failed)
print("Output:", output_path)

print("\nSample movies:")
print(df[["title", "poster_url"]].head(10))
