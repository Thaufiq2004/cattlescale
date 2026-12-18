"""CattleScale - estimate cattle body weight from photos. Run: streamlit run app.py"""
import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

from src import cattlescale_infer as cs

st.set_page_config(page_title="CattleScale", page_icon="🐄", layout="centered")

NICE = {"MALE_BULL": "Bull", "FEMALE_HEIFER": "Heifer", "RED": "Red", "NON_RED": "Not red",
        "HOSTINE_CROSS": "Holstein cross", "PABNA_BREED": "Pabna", "MIR_KADIM": "Mir Kadim",
        "RED_CHITTAGONG": "Red Chittagong"}
NOT_SURE = "Not sure"


def nice(v):
    return NICE.get(v, str(v).replace("_", " ").title())


@st.cache_data
def get_card():
    return cs.load_card()


@st.cache_resource(show_spinner="Loading models (the first run takes a minute)...")
def load_all():
    return {"full": cs.load_bundle("full"), "photo": cs.load_bundle("photo"),
            "vision": cs.load_vision()}


def read_photo(uploaded):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(uploaded.getvalue()))).convert("RGB")
    img.thumbnail((2000, 2000))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def pick(label, options, fmt=nice):
    return st.selectbox(label, [NOT_SURE] + list(options),
                        format_func=lambda v: v if v == NOT_SURE else fmt(v))


card = get_card()

st.title("🐄 CattleScale")
st.write("Estimate your cattle's body weight from photos. No scale, no code.")

with st.expander("📸 How to take good photos (read first)"):
    st.markdown(
        "- Take **2 to 4 photos of the same animal** (more photos = better estimate).\n"
        "- The **whole body** must be visible, standing on flat ground, from a few metres away.\n"
        "- Use **daylight**, hold the phone at about mid-body height, and keep other cattle "
        "and people out of the frame.\n"
        "- Mix angles, for example both sides and a rear three-quarter view.\n"
        "- Works best for **bulls about 2 to 3 years old**, like the training data."
    )

st.subheader("1. Upload photos")
files = st.file_uploader("Photos of ONE animal (JPG, PNG, or HEIC)", type=["jpg", "jpeg", "png", "heic", "heif"],
                         accept_multiple_files=True)
if len(files) > 4:
    st.warning("Using the first 4 photos only.")
    files = files[:4]
if files:
    st.image([f.getvalue() for f in files], width=150)

st.subheader("2. Add what you know")
mode = st.radio("Accuracy mode", ["Photos + height (more accurate)", "Photos only"],
                horizontal=True)
details = None
if mode.startswith("Photos +"):
    unit = st.radio("Height unit", ["cm", "inches"], horizontal=True)
    lo, hi = card["ranges"]["height_in"]
    if unit == "cm":
        h = st.number_input("Height at the shoulder (cm)", 50.0, 200.0, 117.0, 0.5)
        h_in = h / 2.54
    else:
        h = st.number_input("Height at the shoulder (inches)", 20.0, 80.0, 46.0, 0.5)
        h_in = h
    if not (lo - 2 <= h_in <= hi + 2):
        st.warning(f"This height is outside the range the model learned ({lo * 2.54:.0f} to "
                   f"{hi * 2.54:.0f} cm). The estimate may be unreliable.")
    with st.expander("More details (optional, leave as 'Not sure' if unknown)"):
        ch = card["choices"]
        age = pick("Age (years)", ch["age_in_year"], fmt=lambda v: f"{v:g} years")
        teeth = pick("Permanent front teeth", ch["teeth"], fmt=lambda v: f"{v} teeth")
        sex = pick("Sex", ch["sex"])
        color = pick("Colour", ch["color"])
        breed = pick("Breed", ch["breed"])
    details = {
        "height_in_inch": h_in,
        "age_in_year": np.nan if age == NOT_SURE else age,
        "teeth": np.nan if teeth == NOT_SURE else teeth,
        "sex": "UNKNOWN" if sex == NOT_SURE else sex,
        "color": "UNKNOWN" if color == NOT_SURE else color,
        "breed": "UNKNOWN" if breed == NOT_SURE else breed,
    }

st.subheader("3. Get the estimate")
if st.button("⚖️ Estimate weight", type="primary", disabled=not files):
    app = load_all()
    detector, net, transform = app["vision"]
    feats, previews, failed = [], [], []
    with st.spinner("Analysing photos..."):
        for i, f in enumerate(files, 1):
            ft, prev = cs.view_features(read_photo(f), detector, net, transform)
            if ft is None:
                failed.append(i)
            else:
                feats.append(ft)
                previews.append(prev)
    if failed:
        st.warning(f"No cow found in photo(s) {failed}. Try a clearer, full-body photo.")
    if not feats:
        st.error("Could not find a cow in any photo.")
        st.stop()

    key = "full" if details is not None else "photo"
    bundle = app[key]
    row = cs.build_row(bundle["emb_cols"], cs.combine_views(feats), details)
    kg = cs.predict_weight(bundle, row)
    mae = card["models"][key]["mae_kg"]

    st.success("Done!")
    c1, c2 = st.columns(2)
    c1.metric("Estimated weight", f"{kg:.0f} kg", f"about {kg * 2.2046:.0f} lb", delta_color="off")
    c2.metric("Typical error", f"± {mae:.0f} kg", f"{len(feats)} photo(s) used", delta_color="off")
    lo_kg, hi_kg = card["ranges"]["weight_kg"]
    if not (lo_kg <= kg <= hi_kg):
        st.warning("This estimate is outside the weights the model was trained on. Treat it with caution.")
    st.caption("Green boxes show the animal the model used. If a box is on the wrong animal, retake the photo.")
    st.image(previews, width=200)

with st.expander("🧪 Body Condition Score (BCS): under construction"):
    st.write("BCS estimation and feed advice are being developed. They need photos scored "
             "by experts, and are not part of this release.")

st.divider()
st.caption("Estimates only, not a substitute for a weighing scale. Trained on 513 cattle "
           "(mostly local bulls, 2 to 3 years old, Bangladesh), so it can be less accurate for "
           "other breeds, ages, sexes or regions. Dataset: CID (Shagor et al., 2022).")
