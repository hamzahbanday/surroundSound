"""Streamlit application for SurroundSound."""

import streamlit as st
app = st.App("app.py")

st.set_page_config(page_title="SurroundSound", page_icon="🎵")

st.title("SurroundSound")
st.write("Discover music inspired by your surroundings.")

uploaded_image = st.file_uploader(
    "Upload a photograph of your surroundings",
    type=["jpg", "jpeg", "png"],
)

if uploaded_image is not None:
    st.image(uploaded_image, caption="Your uploaded photograph")
    st.info("Image analysis and music recommendations are coming soon.")

if __name__ == "__main__":
    app.run()
