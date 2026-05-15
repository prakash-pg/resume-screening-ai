"""
app.py
------
Streamlit Web App for Resume Screening AI

Run with:
    streamlit run app.py
"""

import os
import sys
import joblib
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.preprocess import preprocess, extract_text_from_uploaded_file
from src.predict import predict_category

# ── Page Configuration ─────────────────────────────────────
st.set_page_config(
    page_title="Resume Screening AI",
    page_icon="📄",
    layout="centered"
)

# ── Custom Styling ──────────────────────────────────────────
st.markdown("""
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f4e79;
        text-align: center;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .result-box {
        background-color: #e8f4ea;
        border-left: 5px solid #2e7d32;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 600;
        color: #1b5e20;
    }
    </style>
""", unsafe_allow_html=True)


# ── Header ──────────────────────────────────────────────────
st.markdown('<div class="main-title">📄 Resume Screening AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload a resume and instantly predict the best-fit job category</div>', unsafe_allow_html=True)
st.divider()


# ── Load Model ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = "models/resume_screening_model.pkl"
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)

model = load_model()

if model is None:
    st.error("⚠️ Model not found! Please train the model first by running:\n\n`python src/train.py`")
    st.stop()


# ── Input Section ───────────────────────────────────────────
st.subheader("📥 Input Resume")
input_method = st.radio("Choose input method:", ["Upload PDF", "Paste Text"], horizontal=True)

resume_text = ""

if input_method == "Upload PDF":
    uploaded_file = st.file_uploader("Upload your resume (PDF only)", type=["pdf"])
    if uploaded_file:
        with st.spinner("Extracting text from PDF..."):
            resume_text = extract_text_from_uploaded_file(uploaded_file)
        if resume_text.strip():
            with st.expander("📃 View Extracted Text"):
                st.text(resume_text[:1000] + "..." if len(resume_text) > 1000 else resume_text)
        else:
            st.warning("⚠️ Could not extract text from this PDF. Try pasting the text instead.")

else:
    resume_text = st.text_area(
        "Paste your resume text here:",
        height=250,
        placeholder="e.g. Python developer with 3 years experience in machine learning, data analysis..."
    )


# ── Predict Button ──────────────────────────────────────────
st.divider()

if st.button("🔍 Analyse Resume", use_container_width=True, type="primary"):
    if not resume_text.strip():
        st.warning("⚠️ Please provide a resume first.")
    else:
        with st.spinner("Analysing resume..."):
            category, scores = predict_category(model, resume_text)

        # Result
        st.subheader("🎯 Prediction Result")
        st.markdown(f'<div class="result-box">Best Match: {category}</div>', unsafe_allow_html=True)
        st.markdown("")

        # Confidence Chart
        st.subheader("📊 Confidence Scores")
        categories = list(scores.keys())
        values = [v * 100 for v in scores.values()]
        colors = ["#2e7d32" if c == category else "#90caf9" for c in categories]

        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.barh(categories, values, color=colors)
        ax.set_xlabel("Confidence (%)")
        ax.set_xlim(0, 100)
        ax.invert_yaxis()

        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=10)

        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

        # Tips
        st.subheader("💡 Tips to Improve Your Resume")
        tips = {
            "Data Science":    "Add more keywords: Python, pandas, scikit-learn, deep learning, SQL, model evaluation",
            "Web Development": "Add more keywords: React, Node.js, REST API, JavaScript, HTML, CSS, Git",
            "Cybersecurity":   "Add more keywords: penetration testing, SIEM, threat analysis, CISSP, firewalls",
            "IoT":             "Add more keywords: Arduino, MQTT, Raspberry Pi, embedded systems, sensors",
            "HR":              "Add more keywords: talent acquisition, HRIS, performance management, onboarding",
        }
        st.info(tips.get(category, "Make sure to include relevant technical skills and keywords."))


# ── Footer ───────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center style='color:gray;font-size:0.85rem'>Built with ❤️ using Python & Streamlit | Resume Screening AI</center>",
    unsafe_allow_html=True
)
