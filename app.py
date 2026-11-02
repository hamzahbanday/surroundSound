
import streamlit as st

from image_analysis.analyzer import analyze_image
from recommendation.recommender import recommend_songs

st.set_page_config(page_title="SurroundSound", page_icon="🎵")

st.title("SurroundSound")
st.write("Discover music inspired by your surroundings.")

uploaded_image = st.file_uploader(
    "Upload a photograph of your surroundings",
    type=["jpg", "jpeg", "png"],
)

if uploaded_image is not None:
    st.image(uploaded_image, caption="Your uploaded photograph", use_container_width=True,)
    st.info("Image analysis and music recommendations are coming soon.")

# Step 1: Analyze the uploaded image
    visual_profile = analyze_image(uploaded_image)

    st.subheader("Visual Profile")
    st.json(visual_profile)

    # Step 2: Generate music recommendations
    recommendations = recommend_songs(visual_profile)

    st.subheader("Recommended Songs")

    for song in recommendations:
        st.write(f"**{song['title']}**")
        st.write(f"Artist: {song['artist']}")
        st.write(f"Similarity: {song['similarity_score']}")
