"""UI. Layout polish and samples come in step 5."""
import streamlit as st

from checks import BadImage, load_xray
from gradcam import gradcam
from inference import load_model, predict

get_model = st.cache_resource(load_model)  # load once, not on every click

st.title("Bone age estimator")
st.warning("Research demo. Not for medical use. Uploads are not saved.")
file = st.file_uploader("Left-hand X-ray (PNG or JPEG, up to 10 MB)", type=["png", "jpg", "jpeg"])
sex = st.radio("Sex", ["Female", "Male"], index=None, horizontal=True)
if file and sex:
    try:
        img = load_xray(file.getvalue())
    except BadImage as e:
        st.error(str(e))
        st.stop()
    with st.spinner("Analysing..."):
        model = get_model()
        months = predict(model, img, sex)
        heat, _ = gradcam(model, img, sex)
    years, rest = divmod(round(months), 12)
    st.metric("Estimated bone age", f"{years} years {rest} months", help=f"{months:.1f} months")
    st.write(f"{months:.0f} months. Mean absolute error on the test set: 6.21 months.")
    st.image(heat, caption="Grad-CAM: brighter regions raised the estimate. "
                           "It is a rough guide, not proof of what the model used. "
                           "For young children it can highlight background.")
