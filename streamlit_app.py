"""UI only. Checks, model and Grad-CAM live in their own modules."""
from pathlib import Path

import streamlit as st

from checks import BadImage, load_xray
from gradcam import gradcam
from inference import load_model, predict

ROOT = Path(__file__).parent
# label: (image id, sex, true bone age in months)
SAMPLES = {
    "Girl, 2 y (model misses badly)": (1494, "Female", 24),
    "Girl, 8 y 10 m": (6213, "Female", 106),
    "Boy, 9 y": (5727, "Male", 108),
    "Boy, 16 y": (14933, "Male", 192),
}

st.set_page_config(page_title="Bone age estimator", page_icon="🖐️")
get_model = st.cache_resource(load_model)  # load once, not on every click


def years_months(months):
    years, rest = divmod(max(round(months), 0), 12)
    return f"{years} y {rest} m"


st.title("Bone age estimator")
st.caption("Estimates a child's skeletal age from a left-hand X-ray. ResNet-50 + sex, PyTorch.")
st.warning("**Research demo, not for medical use.** Do not make health decisions from this result.")

mode = st.radio("Start with", ["Sample X-ray", "Upload your own"], horizontal=True)
data = sex = truth = None
if mode == "Sample X-ray":
    name = st.radio("Pick a sample", list(SAMPLES), index=None)
    if name:
        image_id, sex, truth = SAMPLES[name]
        data = (ROOT / "samples" / f"{image_id}.png").read_bytes()
else:
    file = st.file_uploader("Left-hand X-ray (PNG or JPEG, up to 10 MB)", type=["png", "jpg", "jpeg"])
    sex = st.radio("Sex", ["Female", "Male"], index=None, horizontal=True)
    st.caption("Your upload is processed in memory and not saved by this app. "
               "Do not upload images that show a name or other personal details.")
    if file and sex:
        data = file.getvalue()
    elif file:
        st.info("Select the sex to get a result.")

if data:
    try:
        img = load_xray(data)
    except BadImage as e:
        st.error(str(e))
        st.stop()
    with st.spinner("Analysing (the first run takes longer)..."):
        model = get_model()
        months = predict(model, img, sex)
        heat, _ = gradcam(model, img, sex)

    left, right = st.columns(2)  # Streamlit stacks these on narrow screens
    left.metric("Estimated bone age", years_months(months))
    left.caption(f"{months:.1f} months")
    if truth is not None:
        right.metric("Recorded bone age", years_months(truth))
        right.caption(f"Model error: {months - truth:+.1f} months")
    st.write("Average error on the test set is **6.21 months**; 88% of cases are within 12 months. "
             "A single result can be much further off.")
    left, right = st.columns(2)
    left.image(img, caption="X-ray", width="stretch")
    right.image(heat, caption="Grad-CAM: areas that raised the estimate", width="stretch")

with st.expander("How it works and limitations"):
    st.markdown(
        "- Trained on the RSNA Pediatric Bone Age dataset; tested on 1,262 held-out images.\n"
        "- Six slightly altered views of each image are averaged (test-time augmentation).\n"
        "- Average error is highest for ages 0 to 3 years (8.3 months, only 38 test images).\n"
        "- Not tested on images from other hospitals, including Indian ones.\n"
        "- Upload checks cannot tell a hand X-ray from other greyscale images.\n"
        "- Grad-CAM is a rough guide and can highlight background, especially for young children."
    )
st.caption("[Code](https://github.com/Sharanyapshetty7/bone-age) · Samples: "
           "[RSNA Pediatric Bone Age Challenge](https://www.rsna.org/artificial-intelligence/"
           "ai-image-challenge/rsna-pediatric-bone-age-challenge-2017), Halabi et al., "
           "Radiology 2018; 290(2):498-503.")
