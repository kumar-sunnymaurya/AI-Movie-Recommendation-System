
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="CineMatch AI",
    page_icon="🎬",
    layout="wide"
)

# Load movie dataset
@st.cache_data
def load_movies():
    path = Path(__file__).parent / "data" / "movies.csv"
    df = pd.read_csv(path).fillna("")

    df["features"] = (
        df["genres"].astype(str) + " " +
        df["description"].astype(str) + " " +
        df["keywords"].astype(str)
    )
    return df

# Build AI recommendation model
@st.cache_resource
def build_model(features):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(features)
    return cosine_similarity(matrix)

movies = load_movies()
similarity = build_model(movies["features"].tolist())

# Professional CSS
st.markdown("""
<style>
.stApp {
    background: #0b1020;
    color: #ffffff;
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
    font-size: 42px;
    color: white;
    margin-bottom: 8px;
}
.hero p {
    color: #c6d0e2;
    font-size: 16px;
}
.movie-card {
    background: #171f33;
    border: 1px solid #303c55;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 15px;
    min-height: 190px;
}
.movie-card h3 {
    color: #ffffff;
}
.movie-card p {
    color: #c4cde0;
}
.tag {
    color: #b9a6ff;
    background: #30294b;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 12px;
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

# Sidebar
with st.sidebar:
    st.title("🎬 CineMatch AI")
    st.caption("Your AI-powered movie companion")
    st.divider()

    st.subheader("Navigation")
    page = st.radio(
        "Choose section",
        ["Home", "Explore Movies", "About AI"]
    )

    st.divider()
    st.caption("Powered by Python & Machine Learning")

# Homepage
if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Discover Your Next Favourite Movie 🍿</h1>
        <p>Smart recommendations powered by Artificial Intelligence.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Movies", len(movies))
    col2.metric("AI Technology", "TF-IDF")
    col3.metric("Recommendation", "Content-Based")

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
            (i, score) for i, score in scores if i != idx
        ][:count]

        st.success(f"Because you liked {selected}!")

        cols = st.columns(2)

        for n, (movie_idx, score) in enumerate(results):

            movie = movies.iloc[movie_idx]

            with cols[n % 2]:
                st.markdown(f"""
                <div class="movie-card">
                    <h3>🎥 {movie['title']}</h3>
                    <p><span class="tag">{movie['genres']}</span></p>
                    <p>{movie['description']}</p>
                    <p><b>AI Similarity:</b> {score * 100:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)

# Explore page
elif page == "Explore Movies":

    st.title("🔎 Explore Movies")
    st.write("Search and discover movies from our collection.")

    search = st.text_input(
        "Search movies",
        placeholder="Enter movie name..."
    )

    genres = sorted(set(
        g.strip()
        for row in movies["genres"]
        for g in row.split()
    ))

    genre = st.selectbox("Select genre", ["All"] + genres)

    filtered = movies.copy()

    if search:
        filtered = filtered[
            filtered["title"].str.contains(
                search, case=False, na=False
            )
        ]

    if genre != "All":
        filtered = filtered[
            filtered["genres"].str.contains(
                genre, case=False, na=False
            )
        ]

    st.write(f"Found {len(filtered)} movies")

    for _, movie in filtered.iterrows():
        st.markdown(f"""
        <div class="movie-card">
            <h3>🎬 {movie['title']}</h3>
            <p><span class="tag">{movie['genres']}</span></p>
            <p>{movie['description']}</p>
        </div>
        """, unsafe_allow_html=True)

# About AI page
elif page == "About AI":

    st.title("🤖 About CineMatch AI")

    st.write("""
    CineMatch AI is an Artificial Intelligence project
    that recommends movies based on user preferences.
    """)

    st.subheader("Machine Learning Techniques")

    st.markdown("""
    **1. Content-Based Filtering**

    Recommends movies with similar features.

    **2. TF-IDF**

    Converts movie descriptions and keywords into
    numerical vectors.

    **3. Cosine Similarity**

    Calculates similarity between movie vectors.

    **4. Recommendation Engine**

    Ranks movies and returns the most similar results.
    """)

    st.info(
        "This project currently uses a content-based "
        "recommendation algorithm."
    )

st.divider()
st.caption("CineMatch AI | Artificial Intelligence Project | Python + Machine Learning")
