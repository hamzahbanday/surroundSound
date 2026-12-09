import streamlit as st

import ui_helpers as ui
from image_analysis.analyzer import analyze_image
from recommendation.recommender import recommend_songs

MIN_SONGS, MAX_SONGS, DEFAULT_SONGS = 1, 5, 3  # playlist length range (slider)

PROFILE_LABELS = {
    "brightness": ("Brightness", "How bright vs. dim the scene looks"),
    "warmth": ("Warmth", "How warm (golden/red) vs. cool (blue/grey) the colours are"),
    "valence": ("Valence", "Mood from sad (0) to happy (1)"),
    "arousal": ("Arousal", "Energy from calm (0) to energetic (1)"),
}

LEFT_KEYS = ["brightness", "warmth"]
RIGHT_KEYS = ["valence", "arousal"]

st.set_page_config(page_title="SurroundSound", page_icon="🎵")

st.markdown(
    """
    <style>
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    [class*="st-key-rec_"] {
        animation: fadeInUp 0.8s ease-out both;
    }
    .st-key-rec_1 { animation-delay: 0.1s; }
    .st-key-rec_2 { animation-delay: 0.4s; }
    .st-key-rec_3 { animation-delay: 0.7s; }
    .st-key-rec_4 { animation-delay: 1.0s; }
    .st-key-rec_5 { animation-delay: 1.3s; }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def get_tracks():
    return ui.load_tracks()

def _text(value):
    """Return value as a clean string, or '' if missing (pandas gives NaN for blanks)."""
    return value.strip() if isinstance(value, str) else ""

def profile_meter(visual_profile, key):
    """One visual-profile score: label with a (?) tooltip, then a bar."""
    label, help_text = PROFILE_LABELS[key]
    value = float(visual_profile.get(key, 0))
    st.markdown(f"**{label}**", help=help_text)
    st.progress(min(max(value, 0.0), 1.0), text=f"{value:.2f}")

st.title("SurroundSound", text_alignment="center")
st.write("There's music all around you. Create a custom soundtrack for your own life, one photo at a time...")

uploaded_image = st.file_uploader(
    "Upload a photograph to begin.",
    type=["jpg", "jpeg", "png"],
)

num_songs = st.slider(
    "How many songs do you want?",
    min_value=MIN_SONGS,
    max_value=MAX_SONGS,
    value=DEFAULT_SONGS,
)

if uploaded_image is not None:
    # Photo in the middle, visual profile split two-and-two on either side
    left_col, mid_col, right_col = st.columns([1, 2, 1], vertical_alignment="center")

    with mid_col:
        # PI1: display the uploaded photo
        st.image(uploaded_image, caption="Your uploaded photograph", use_container_width=True)

    # PI2: image analysis -> recommendation (format documented in docs/io_format.md)
    try:
        with st.spinner("Analyzing your photo..."):
            visual_profile = analyze_image(uploaded_image)
            uploaded_image.seek(0)
    except Exception as e:
        st.error(f"Image analysis failed: {e}")
        st.stop()

    # PI4: visual profile (compact, either side of the photo)
    with left_col:
        for key in LEFT_KEYS:
            profile_meter(visual_profile, key)
    with right_col:
        for key in RIGHT_KEYS:
            profile_meter(visual_profile, key)

    try:
        tracks = get_tracks()
        results = recommend_songs(visual_profile, n=num_songs)
    except Exception as e:
        st.error(f"Could not generate recommendations: {e}")
        st.stop()

    st.subheader("Recommended Songs")
    if not results:
        st.warning("No recommendations were returned.")

    for rank, rec in enumerate(results, start=1):
        track = ui.enrich(rec, tracks)  # PI3: add metadata + acoustic features
        with st.container(border=True, key=f"rec_{rank}"):
            st.markdown(f"**{rank}. {track['title']}** — {track['artist']}")
            score = track.get("similarity_score")
            if score is not None:
                st.progress(min(max(float(score), 0.0), 1.0),
                            text=f"Similarity: {float(score):.2f}")

            if track.get("genre"):
                st.caption(str(track["genre"]))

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

    # Credits for the recommended tracks only (hidden until a photo is uploaded)
    if results:
        with st.expander("Music credits & licences"):
            st.caption(
                "Used under Creative Commons licences for non-commercial, "
                "academic demonstration. Tracks remain the property of their creators."
            )
            for rec in results:
                t = ui.enrich(rec, tracks)
                title, artist = _text(t.get("title")), _text(t.get("artist"))
                licence, licence_url = _text(t.get("license")), _text(t.get("license_url"))
                source_url = _text(t.get("source_url"))

                line = f"**{title}** by {artist}"
                if source_url:
                    line += f" · [Source]({source_url})"
                if licence and licence_url:
                    line += f" · [{licence}]({licence_url})"
                elif licence:
                    line += f" · {licence}"
                st.markdown(f"- {line}")