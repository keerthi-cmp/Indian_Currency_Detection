
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "currency_svm.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"

CURRENCY_PROMPT = (
    "a photograph of an Indian rupee banknote, showing "
    "printed Indian currency artwork and denomination"
)

# Compare currency against common unrelated image types.
# This screening reduces some false positives but cannot
# guarantee that every unrelated image will be rejected.
PROMPT_GROUPS = [
    [
        CURRENCY_PROMPT,
        "a photograph of a landscape or natural scenery",
        "a photograph of a person or human face",
        "a photograph of an animal",
        "a photograph of a building or house",
        "a photograph of food",
        "a photograph of a mobile phone or electronic device",
        "a photograph of a book, letter, or printed document",
        "a photograph of clothing or fabric",
        "a photograph of a vehicle",
        "a photograph of a computer screen",
        "a photograph of a table or household object",
    ],
    [
        "the front or back of an Indian banknote with rupee "
        "denomination, printed artwork, and security features",
        "an ordinary photograph that does not show a banknote",
        "a paper document, receipt, form, or newspaper",
        "a close-up photograph of a person's face",
        "a photograph of a street, road, or building",
        "a photograph of an animal or plant",
        "a photograph of a screen displaying text",
        "a photograph of a bag, cloth, or other object",
    ],
]

# Screening thresholds. These are heuristic scores,
# not probabilities.
MIN_CURRENCY_SCORE = 0.35
MIN_SCORE_MARGIN = 0.08


# =========================================================
# STREAMLIT PAGE
# =========================================================

st.set_page_config(
    page_title="NoteSure | Indian Currency Authenticity Detection",
    page_icon="💵",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# THEME
# =========================================================

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

with st.sidebar:
    st.markdown("## 💵 NoteSure")
    st.caption("Indian Currency Scanner")
    st.markdown("---")
    st.markdown("### ⚙️ Settings")

    theme = st.radio(
        "Choose appearance",
        ["Light", "Dark"],
        index=0 if st.session_state.theme == "Light" else 1,
        horizontal=True,
        key="theme_choice",
    )

    st.session_state.theme = theme

if theme == "Dark":
    bg = "#0E1117"
    text = "#F1F5F9"
    card = "#1B2430"
    border = "#374151"
    muted = "#CBD5E1"
else:
    bg = "#FFFFFF"
    text = "#111827"
    card = "#F8FAFC"
    border = "#E2E8F0"
    muted = "#64748B"

st.markdown(
    f"""
    <style>
    .stApp {{
        background: {bg};
        color: {text};
    }}

    [data-testid="stHeader"] {{
        background: {bg};
    }}

    [data-testid="stSidebar"] {{
        background: {card};
        border-right: 1px solid {border};
    }}

    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    label {{
        color: {text};
    }}

    div.stButton > button {{
        border-radius: 9px;
        min-height: 42px;
        font-weight: 600;
    }}

    .ns-card {{
        background: {card};
        border: 1px solid {border};
        border-radius: 14px;
        padding: 18px;
        margin-bottom: 12px;
    }}

    .ns-muted {{
        color: {muted};
    }}

    .ns-title {{
        font-size: 2.1rem;
        font-weight: 750;
        line-height: 1.25;
        color: {text};
    }}

    .ns-red {{
        color: #DC2626;
    }}

    .ns-metric {{
        font-size: 2.4rem;
        font-weight: 750;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_svm_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find model file: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_feature_extractor():
    return MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(224, 224, 3),
    )


@st.cache_resource
def load_clip_classifier():
    from transformers import pipeline

    return pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        device=-1,
    )


def load_test_accuracy():
    """
    Read measured test accuracy saved by train_model.py.
    Never invent an accuracy percentage.
    """
    if not METRICS_PATH.exists():
        return None

    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            metrics = json.load(file)

        value = metrics.get("test_accuracy")

        if value is None:
            return None

        value = float(value)

        # Accept either a fraction, such as 0.945,
        # or a percentage, such as 94.5.
        if 0 <= value <= 1:
            value *= 100

        if not 0 <= value <= 100:
            return None

        return value

    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


# =========================================================
# IMAGE QUALITY CHECKS
# =========================================================

def validate_image(image):
    arr = np.array(image.convert("RGB"))
    height, width = arr.shape[:2]

    if width < 100 or height < 100:
        return False, "Image is too small. Upload a clearer image."

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    if gray.std() < 8:
        return False, "The image appears blank or too uniform."

    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

    if sharpness < 10:
        return False, "The image is too blurry. Please try again."

    return True, "Image quality checks passed."


# =========================================================
# CURRENCY / NON-CURRENCY SCREENING
# =========================================================

def screen_for_currency(image, classifier):
    """
    Compare the image against two sets of descriptions.

    Currency must rank first in both comparisons and meet
    the heuristic score and margin thresholds.

    CLIP scores are relative scores, NOT probabilities.
    """
    currency_scores = []
    details = []

    for candidates in PROMPT_GROUPS:
        results = classifier(
            image.convert("RGB"),
            candidate_labels=candidates,
        )

        results = sorted(
            results,
            key=lambda item: item["score"],
            reverse=True,
        )

        best = results[0]

        currency_result = next(
            (
                item for item in results
                if item["label"] == candidates[0]
            ),
            None,
        )

        currency_score = (
            float(currency_result["score"])
            if currency_result else 0.0
        )

        second_score = (
            float(results[1]["score"])
            if best["label"] == candidates[0]
            else float(best["score"])
        )

        currency_is_top = best["label"] == candidates[0]
        margin = currency_score - second_score

        currency_scores.append(currency_score)

        details.append({
            "currency_is_top": currency_is_top,
            "score": currency_score,
            "margin": margin,
            "best_label": best["label"],
        })

    # Require currency to rank first in both comparisons.
    passed = all(
        item["currency_is_top"]
        and item["score"] >= MIN_CURRENCY_SCORE
        and item["margin"] >= MIN_SCORE_MARGIN
        for item in details
    )

    average_score = float(np.mean(currency_scores))

    if not passed:
        message = (
            "This image was not confidently recognized as an "
            "Indian banknote. Try a clear photo showing the "
            "whole note, without excessive blur or obstruction."
        )
    else:
        message = (
            "The image passed the currency screening check. "
            "This does not establish that the note is genuine."
        )

    return passed, message, average_score, details


# =========================================================
# MOBILENET FEATURES AND SVM PREDICTION
# =========================================================

def extract_features(image, feature_extractor):
    image = image.convert("RGB").resize((224, 224))

    arr = img_to_array(image)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)

    return feature_extractor.predict(arr, verbose=0)


def predict_currency(image, svm_model, feature_extractor):
    features = extract_features(image, feature_extractor)
    prediction = svm_model.predict(features)[0]

    # Existing project convention:
    # 0 = FAKE, 1 = REAL.
    if isinstance(prediction, (int, np.integer)):
        if int(prediction) == 0:
            label = "FAKE"
        elif int(prediction) == 1:
            label = "REAL"
        else:
            label = str(prediction).upper()
    else:
        value = str(prediction).strip().lower()

        if value == "0" or "fake" in value:
            label = "FAKE"
        elif value == "1" or "real" in value:
            label = "REAL"
        else:
            label = value.upper()

    decision_score = None

    if hasattr(svm_model, "decision_function"):
        try:
            raw = np.asarray(
                svm_model.decision_function(features)
            ).reshape(-1)

            if raw.size == 1:
                decision_score = float(raw[0])

        except Exception:
            pass

    return label, decision_score


# =========================================================
# SIDEBAR INFORMATION
# =========================================================

with st.sidebar:
    st.markdown("---")
    st.markdown("### ℹ️ About NoteSure")

    st.write(
        "An experimental Indian currency image classifier "
        "using MobileNetV2, SVM, and pretrained image screening."
    )

    st.warning(
        "For educational use only. Predictions do not prove "
        "whether a banknote is genuine or counterfeit."
    )


# =========================================================
# MAIN HEADER
# =========================================================

st.markdown(
    '<div class="ns-title">'
    '🛡️ Indian Currency Authenticity Detection'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    Upload a banknote image or capture one with your camera.
    NoteSure screens the image first, then runs the REAL/FAKE
    classifier if the image passes screening.
    """
)

st.info(
    "Experimental results only. A model prediction is not "
    "a substitute for official banknote verification."
)


# =========================================================
# MODEL ACCURACY STATUS
# =========================================================

accuracy = load_test_accuracy()

status_col, accuracy_col = st.columns([1, 2])

with status_col:
    st.markdown("**Model status**")

    if MODEL_PATH.exists():
        st.success("SVM model file found")
    else:
        st.error("SVM model file missing")

with accuracy_col:
    st.markdown("**Measured test accuracy**")

    if accuracy is not None:
        st.markdown(
            f'<div class="ns-metric">{accuracy:.2f}%</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            "Measured on the held-out test set during training. "
            "This is not the probability that a particular note is real."
        )
    else:
        st.warning(
            "Not recorded yet. Save test accuracy from train_model.py "
            "to model_metrics.json; instructions are below."
        )


# =========================================================
# INPUT METHOD: UPLOAD OR CAMERA, NOT BOTH
# =========================================================

st.markdown("### Select input method")

input_mode = st.radio(
    "Choose one input method",
    ["Upload Image", "Use Camera"],
    horizontal=True,
    label_visibility="collapsed",
    key="input_mode",
)

image = None

if input_mode == "Upload Image":
    uploaded_file = st.file_uploader(
        "Choose a clear banknote image",
        type=["jpg", "jpeg", "png", "webp"],
        key="banknote_upload",
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception:
            st.error("Could not open that image. Please select another.")

else:
    camera_file = st.camera_input(
        "Capture a banknote",
        key="banknote_camera",
    )

    if camera_file is not None:
        try:
            image = Image.open(camera_file).convert("RGB")
        except Exception:
            st.error("Could not read the camera image. Please try again.")


# =========================================================
# SHOW IMAGE AND ANALYZE
# =========================================================

if image is not None:
    st.markdown("### 🖼️ Selected Image")

    st.image(
        image,
        caption="Image selected for analysis",
        use_container_width=True,
    )


if "scan_result" not in st.session_state:
    st.session_state.scan_result = None


if st.button(
    "🔍 Analyze Currency",
    type="primary",
    use_container_width=True,
):
    st.session_state.scan_result = None

    if image is None:
        st.warning(
            "Please upload an image or capture one with the camera first."
        )

    else:
        try:
            with st.spinner("Checking image quality..."):
                valid, quality_message = validate_image(image)

            if not valid:
                st.session_state.scan_result = {
                    "status": "rejected",
                    "message": quality_message,
                }

            else:
                with st.spinner(
                    "Loading the pretrained currency screening model..."
                ):
                    clip = load_clip_classifier()

                with st.spinner(
                    "Checking whether the image resembles currency..."
                ):
                    (
                        passed,
                        screen_message,
                        screen_score,
                        screen_details,
                    ) = screen_for_currency(image, clip)

                if not passed:
                    st.session_state.scan_result = {
                        "status": "rejected",
                        "message": screen_message,
                        "screen_score": screen_score,
                        "screen_details": screen_details,
                    }

                else:
                    with st.spinner(
                        "Running the REAL / FAKE classifier..."
                    ):
                        svm = load_svm_model()
                        feature_extractor = load_feature_extractor()

                        label, decision_score = predict_currency(
                            image,
                            svm,
                            feature_extractor,
                        )

                    # Estimate a bounded indicator from the absolute
                    # SVM decision margin for display only.
                    #
                    # IMPORTANT:
                    # This is NOT a calibrated probability and does
                    # not represent the probability of authenticity.
                    confidence_indicator = None

                    if decision_score is not None:
                        confidence_indicator = float(
                            100.0 * (
                                1.0
                                - np.exp(
                                    -min(abs(decision_score), 50.0)
                                )
                            )
                        )

                    st.session_state.scan_result = {
                        "status": "classified",
                        "label": label,
                        "screen_score": screen_score,
                        "screen_details": screen_details,
                        "decision_score": decision_score,
                        "confidence_indicator": confidence_indicator,
                    }

        except Exception as error:
            st.session_state.scan_result = {
                "status": "error",
                "message": str(error),
            }


# =========================================================
# RESULTS
# =========================================================

result = st.session_state.scan_result

if result is not None:
    st.markdown("---")
    st.markdown("## 📊 Analysis Result")

    if result["status"] == "rejected":
        st.error("⛔ Image rejected during screening")
        st.write(result["message"])

        if "screen_score" in result:
            st.caption(
                f"Average currency screening score: "
                f"{result['screen_score']:.3f} "
                "(relative model score, not a probability)"
            )

    elif result["status"] == "error":
        st.error("Analysis could not be completed.")
        st.code(result["message"])

    elif result["status"] == "classified":
        label = result["label"]

        if label == "REAL":
            st.success("✅ Prediction: REAL")
        elif label == "FAKE":
            st.error("🚨 Prediction: FAKE")
        else:
            st.warning(f"Prediction: {label}")

        st.caption(
            f"Average currency screening score: "
            f"{result['screen_score']:.3f} "
            "(not a probability)"
        )

        # =================================================
        # NEW: CONFIDENCE INDICATOR
        # =================================================

        confidence_indicator = result.get("confidence_indicator")

        if confidence_indicator is not None:
            st.metric(
                "Estimated model confidence indicator",
                f"{confidence_indicator:.1f}%",
            )

            st.caption(
                "This indicator is derived from the SVM decision margin. "
                "It is not a calibrated probability and does not represent "
                "the chance that the banknote is genuine."
            )
        else:
            st.caption(
                "Confidence indicator is unavailable for this model."
            )

        decision_score = result.get("decision_score")

        if decision_score is not None:
            st.caption(
                f"Raw SVM decision score: {decision_score:.3f} "
                "(not a probability)"
            )

        st.warning(
            "This prediction is experimental. A REAL prediction "
            "does not authenticate the banknote. Verify it using "
            "official RBI guidance or professional verification."
        )

        if st.button("🔊 Speak Result"):
            speech_text = (
                f"NoteSure prediction: {label}. "
                "This result is experimental and is not proof "
                "of banknote authenticity."
            )

            components.html(
                f"""
                <script>
                const textToSpeak = {json.dumps(speech_text)};

                if ("speechSynthesis" in window) {{
                    window.speechSynthesis.cancel();

                    const utterance =
                        new SpeechSynthesisUtterance(textToSpeak);

                    window.speechSynthesis.speak(utterance);
                }}
                </script>
                """,
                height=1,
            )
