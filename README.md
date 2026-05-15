# 📄 Resume Screening AI

An intelligent Resume Screening system built with Python and Machine Learning that automatically classifies resumes into job categories.

---

## 🎯 Features

- 📂 Upload PDF resumes or paste text directly
- 🤖 Automatically predicts the best-fit job category
- 📊 Shows confidence scores for all categories
- 💡 Provides keyword tips to improve your resume
- 🌐 Interactive web app built with Streamlit

---

## 🗂️ Supported Job Categories

| Category | Examples |
|---|---|
| Data Science | ML Engineer, Data Analyst, AI Researcher |
| Web Development | Frontend, Backend, Full Stack Developer |
| Cybersecurity | Security Analyst, Penetration Tester |
| IoT | Embedded Engineer, IoT Solutions Architect |
| HR | Recruiter, HR Manager, Talent Acquisition |

---

## 🛠️ Tech Stack

- **Python** — Core programming language
- **scikit-learn** — TF-IDF Vectorizer + Random Forest Classifier
- **Streamlit** — Interactive web application
- **PyPDF2** — PDF text extraction
- **Matplotlib** — Confidence score visualization
- **pandas / numpy** — Data handling

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/prakash-pg/resume-screening-ai.git
cd resume-screening-ai
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model
```bash
python src/train.py
```

### 4. Run the Web App
```bash
streamlit run app.py
```

Then open your browser at: `http://localhost:8501`

---

## 📁 Project Structure

```
resume-screening-ai/
│
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── .gitignore
├── README.md
│
├── src/
│   ├── preprocess.py       # Text extraction & cleaning
│   ├── model.py            # ML model definition
│   ├── train.py            # Model training script
│   └── predict.py          # Inference / prediction script
│
├── models/
│   └── resume_screening_model.pkl   # Saved trained model
│
└── data/
    └── sample_resumes/     # Place your PDF resumes here
```

---

## 📊 How It Works

```
PDF Resume / Text Input
        ↓
Text Extraction (PyPDF2)
        ↓
Text Cleaning (lowercase, remove URLs, punctuation)
        ↓
TF-IDF Vectorization (text → numbers)
        ↓
Random Forest Classifier
        ↓
Predicted Job Category + Confidence Scores
```

---

## 👨‍💻 Author

**Prakash**
Research Scholar — VIT Vellore
[GitHub](https://github.com/prakash-pg)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
