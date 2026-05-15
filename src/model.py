"""
model.py
--------
Defines the Resume Screening ML Pipeline:
- TF-IDF Vectorizer  : converts text into numbers the model understands
- Random Forest       : classifies the resume into a job category
"""

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC


def build_model(classifier="random_forest"):
    """
    Builds a scikit-learn Pipeline:
      Step 1 → TF-IDF Vectorizer  (text → numbers)
      Step 2 → Classifier          (numbers → job category)

    Args:
        classifier: "random_forest" or "svm"
                    Random Forest is easier to understand for beginners.
                    SVM is faster and often more accurate for text.

    Returns:
        A scikit-learn Pipeline object
    """

    # TF-IDF converts words into a matrix of numbers.
    # - max_features=5000 : only use the top 5000 most important words
    # - ngram_range=(1,2) : consider single words AND two-word phrases
    #   e.g. "machine learning" is more meaningful than just "machine"
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english"   # ignore common words like "the", "is", "and"
    )

    if classifier == "svm":
        clf = LinearSVC(max_iter=1000)
    else:
        # Random Forest: builds many decision trees and votes on the answer
        clf = RandomForestClassifier(
            n_estimators=100,   # number of trees
            random_state=42     # ensures same results every run
        )

    # Pipeline chains the two steps together automatically
    model = Pipeline([
        ("tfidf", tfidf),
        ("classifier", clf)
    ])

    return model
