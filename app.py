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

# PI4: visual profile
    st.subheader("Visual Profile")
    st.caption("Scores from 0 to 1 describing your photo.")
    for key, (label, help_text) in PROFILE_LABELS.items():
        value = float(visual_profile.get(key, 0))
        st.progress(min(max(value, 0.0), 1.0), text=f"{label}: {value:.2f}")
        st.caption(help_text)
        
try:
        tracks = get_tracks()
        if use_demo:
            results = ui.demo_recommend(visual_profile, tracks, DEFAULT_LIMIT)
        else:
            results = recommend_songs(visual_profile)[:DEFAULT_LIMIT]
    except Exception as e:
        st.error(f"Could not generate recommendations: {e}")
        st.stop()

    st.subheader("Recommended Songs")
    if not results:
        st.warning("No recommendations were returned.")

    for rank, rec in enumerate(results, start=1):
        track = ui.enrich(rec, tracks)  # PI3: add metadata + acoustic features
        with st.container(border=True):
            st.markdown(f"**{rank}. {track['title']}** — {track['artist']}")
            score = track.get("similarity_score")
            if score is not None:
                st.progress(min(max(float(score), 0.0), 1.0),
                            text=f"Similarity: {float(score):.2f}")

            details = [str(track[k]) for k in ("genre", "license") if track.get(k)]
            if details:
                st.caption(" · ".join(details))

            audio_path = ui.ROOT / str(track.get("file_path", ""))
            if audio_path.is_file():
                st.audio(str(audio_path))

            c1, c2, c3 = st.columns(3)
            if ui._ok(track.get("tempo")):
                c1.metric("Tempo", f"{track['tempo']:.0f} BPM")
            if ui._ok(track.get("rms_energy")):
                c2.metric("Energy (RMS)", f"{track['rms_energy']:.3f}")
            if ui._ok(track.get("spectral_centroid")):
                c3.metric("Brightness (Hz)", f"{track['spectral_centroid']:.0f}")

            # PI4: explanation
            st.info(ui.explain(visual_profile, track))
