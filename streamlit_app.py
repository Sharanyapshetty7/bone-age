"""Minimal UI for now. Input checks, Grad-CAM and layout come in steps 4 and 5."""
import streamlit as st
from PIL import Image

from inference import load_model, predict

get_model = st.cache_resource(load_model)  # load once, not on every click

st.title("Bone age estimator")
st.warning("Research demo. Not for medical use.")
file = st.file_uploader("Hand X-ray", type=["png", "jpg", "jpeg"])
sex = st.radio("Sex", ["Female", "Male"], index=None, horizontal=True)
if file and sex:
    months = predict(get_model(), Image.open(file), sex)
    years, rest = divmod(round(months), 12)
    st.metric("Estimated bone age", f"{months:.0f} months")
    st.write(f"{years} years {rest} months. Mean absolute error on the test set: 6.21 months.")
