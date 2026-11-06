import streamlit as st

import ui_helpers as ui
from image_analysis.analyzer import analyze_image
from recommendation.recommender import recommend_songs

DEFAULT_LIMIT = 3  # playlist length (user control comes with PI5)

PROFILE_LABELS = {
    "brightness": ("Brightness", "How bright vs. dim the scene looks"),
    "warmth": ("Warmth", "How warm (golden/red) vs. cool (blue/grey) the colours are"),
    "valence": ("Valence", "Mood from sad (0) to happy (1)"),
    "arousal": ("Arousal", "Energy from calm (0) to energetic (1)"),
}

st.set_page_config(page_title="SurroundSound", page_icon="🎵")

@st.cache_data
def get_tracks():
    return ui.load_tracks()
    
st.title("SurroundSound")
st.write("There's music all around you.")

uploaded_image = st.file_uploader(
    "Upload a photograph of your surroundings and get a song in return",
    type=["jpg", "jpeg", "png"],
)

use_demo = st.sidebar.checkbox(
    "Use demo recommender (temporary)",
    value=True,
    help="Uses a simple stand-in ranking until the real recommender is implemented. "
         "Untick to call recommend_songs() directly.",
)

if uploaded_image is not None:
    # PI1: display the uploaded photo
    st.image(uploaded_image, caption="Your uploaded photograph", use_container_width=True,)
    
    # PI2: image analysis -> recommendation (format documented in docs/io_format.md)
    try:
        with st.spinner("Analyzing your photo..."):
            visual_profile = analyze_image(uploaded_image)
            uploaded_image.seek(0)
    except Exception as e:
        st.error(f"Image analysis failed: {e}")
        st.stop()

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
