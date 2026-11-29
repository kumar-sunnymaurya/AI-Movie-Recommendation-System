
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CineMatch AI",
    page_icon="🎬",
    layout="wide"
)


# ---------------- DATASET ----------------

@st.cache_data
def load_movies():

    base = Path(__file__).parent
    path = base / "data" / "movies_500.csv"

    if not path.exists():
        path = base / "data" / "movies.csv"

    if not path.exists():
        st.error("Movie dataset not found in the data folder.")
        st.stop()

    df = pd.read_csv(path).fillna("")

    required = ["title", "genres", "description", "keywords"]
    for col in required:
        if col not in df.columns:
            df[col] = ""

    if "poster_url" not in df.columns:
        df["poster_url"] = ""

    if "vote_average" not in df.columns:
        df["vote_average"] = ""

    def extract_names(value):
        try:
            data = json.loads(value) if isinstance(value, str) else value
            if isinstance(data, list):
                return " ".join(
                    item.get("name", "")
                    for item in data
                    if isinstance(item, dict)
                )
        except (json.JSONDecodeError, TypeError):
            pass
        return str(value)

    df["genres_display"] = df["genres"].apply(extract_names)
    df["keywords_display"] = df["keywords"].apply(extract_names)

    df["features"] = (
        df["genres_display"] + " " +
        df["description"].astype(str) + " " +
        df["keywords_display"]
    )

    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)

    return df


# ---------------- AI MODEL ----------------

@st.cache_resource
def build_model(features):

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )

    matrix = vectorizer.fit_transform(features)

    similarity = cosine_similarity(matrix)

    return similarity


movies = load_movies()
similarity = build_model(movies["features"].tolist())


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: #0b1020;
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(120deg,#251b46,#173c58,#102033);
    padding: 38px;
    border-radius: 20px;
    margin-bottom: 28px;
    border: 1px solid #34415c;
}

.hero h1 {
    font-size: 40px;
    color: white;
}

.hero p {
    color: #c6d0e2;
    font-size: 16px;
}

.movie-card {
    background: #171f33;
    border: 1px solid #303c55;
    border-radius: 15px;
    padding: 18px;
    margin-bottom: 18px;
}

.movie-card h3 {
    color: white;
}

.movie-card p {
    color: #c4cde0;
}

div[data-testid="stMetric"] {
    background: #171f33;
    border: 1px solid #303c55;
    padding: 15px;
    border-radius: 12px;
}

.stButton button {
    border-radius: 10px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ---------------- MOVIE DISPLAY ----------------

def show_movie(movie, score=None):

    col1, col2 = st.columns([1, 3])

    with col1:
        if movie["poster_url"]:
            st.image(movie["poster_url"], use_container_width=True)
        else:
            st.markdown("🎬 Poster unavailable")

    with col2:
        st.markdown(f"### {movie['title']}")

        st.caption(movie["genres_display"] or "Genre unavailable")

        rating = movie["vote_average"]
        if rating != "":
            try:
                st.write(f"⭐ Rating: {float(rating):.1f}/10")
            except (ValueError, TypeError):
                pass

        if score is not None:
            st.write(f"🤖 AI Similarity: {score * 100:.1f}%")

        description = str(movie["description"])
        st.write(
            description[:350] + "..."
            if len(description) > 350 else description
        )

    st.divider()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🎬 CineMatch AI")
    st.caption("Your AI-powered movie companion")

    st.divider()

    page = st.radio(
        "Navigation",
        ["Home", "Explore Movies", "About AI"]
    )

    st.divider()

    st.caption("Powered by Python & Machine Learning")


# ---------------- HOME PAGE ----------------

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Discover Your Next Favourite Movie 🍿</h1>
        <p>Smart movie recommendations powered by Artificial Intelligence.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Movies", len(movies))
    col2.metric("AI Technology", "TF-IDF")
    col3.metric("Algorithm", "Cosine Similarity")

    st.divider()

    st.header("✨ Find Movies For You")

    selected = st.selectbox(
        "Which movie do you like?",
        movies["title"].tolist()
    )

    count = st.slider(
        "Number of recommendations",
        3, 10, 5
    )

    if st.button("✨ Get Recommendations", use_container_width=True):

        idx = movies.index[movies["title"] == selected][0]

        scores = list(enumerate(similarity[idx]))

        scores = sorted(
            scores,
            key=lambda x: x[1],
            reverse=True
        )

        results = [
            (i, score)
            for i, score in scores
            if i != idx
        ][:count]

        st.success(f"Recommendations based on: {selected}")

        for movie_idx, score in results:
            show_movie(movies.iloc[movie_idx], score)


# ---------------- EXPLORE PAGE ----------------

elif page == "Explore Movies":

    st.title("🔎 Explore Movies")

    st.write("Search and discover movies from our collection.")

    search = st.text_input(
        "Search movies",
        placeholder="Enter movie name..."
    )

    all_genres = set()

    for row in movies["genres_display"]:
        for g in row.split():
            all_genres.add(g)

    genres = sorted(all_genres)

    genre = st.selectbox(
        "Select genre",
        ["All"] + genres
    )

    filtered = movies.copy()

    if search:
        filtered = filtered[
            filtered["title"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

    if genre != "All":
        filtered = filtered[
            filtered["genres_display"].str.contains(
                genre,
                case=False,
                na=False
            )
        ]

    st.write(f"Found {len(filtered)} movies")

    for _, movie in filtered.iterrows():
        show_movie(movie)


# ---------------- ABOUT AI PAGE ----------------

elif page == "About AI":

    st.title("🤖 About CineMatch AI")

    st.write("""
    CineMatch AI is an Artificial Intelligence movie
    recommendation system that suggests movies based
    on their genres, descriptions and keywords.
    """)

    st.subheader("Machine Learning Techniques")

    st.markdown("""
    **1. Content-Based Filtering**

    Recommends movies based on similar movie features.

    **2. TF-IDF (Term Frequency-Inverse Document Frequency)**

    Converts textual movie information into numerical vectors.

    **3. Cosine Similarity**

    Measures similarity between movie feature vectors.

    **4. Recommendation Engine**

    Ranks movies according to their similarity scores.
    """)

    st.subheader("Technology Stack")

    st.markdown("""
    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - TF-IDF Vectorization
    - Cosine Similarity
    - TMDB Movie Dataset
    """)

    st.info(
        "CineMatch AI uses content-based filtering. "
        "It does not currently use collaborative filtering."
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "CineMatch AI | Artificial Intelligence & Machine Learning Project"
)
