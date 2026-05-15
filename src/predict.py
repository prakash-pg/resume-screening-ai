"""
predict.py
----------
Use the trained model to predict the job category of a resume.

Usage:
    python src/predict.py --file data/sample_resumes/my_resume.pdf
    python src/predict.py --text "Python developer with machine learning skills..."
"""

import os
import sys
import joblib
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import preprocess, extract_text_from_pdf


def load_model(model_path="models/resume_screening_model.pkl"):
    """
    Loads the saved trained model from disk.
    
    Args:
        model_path: Path to the saved .pkl model file
    
    Returns:
        The loaded model pipeline
    """
    if not os.path.exists(model_path):
        print("❌ Model not found! Please run training first:")
        print("   python src/train.py")
        sys.exit(1)
    
    model = joblib.load(model_path)
    print(f"✅ Model loaded from: {model_path}")
    return model


def predict_category(model, text):
    """
    Predicts the job category of a resume text.
    
    Args:
        model : Trained scikit-learn pipeline
        text  : Raw resume text (string)
    
    Returns:
        predicted_category : e.g. "Data Science"
        confidence_scores  : dict of {category: probability}
    """
    # Clean the text first
    cleaned = preprocess(text)

    # Predict the category
    predicted_category = model.predict([cleaned])[0]

    # Get confidence scores (probability for each category)
    try:
        probabilities = model.predict_proba([cleaned])[0]
        categories = model.classes_
        confidence_scores = dict(zip(categories, probabilities))
        confidence_scores = dict(
            sorted(confidence_scores.items(), key=lambda x: x[1], reverse=True)
        )
    except AttributeError:
        # LinearSVC doesn't support predict_proba
        confidence_scores = {predicted_category: 1.0}

    return predicted_category, confidence_scores


def main():
    parser = argparse.ArgumentParser(description="Resume Category Predictor")
    parser.add_argument("--file", type=str, help="Path to a PDF resume file")
    parser.add_argument("--text", type=str, help="Resume text directly as a string")
    args = parser.parse_args()

    # Load model
    model = load_model()

    # Get resume text
    if args.file:
        print(f"\n📄 Reading resume from: {args.file}")
        text = extract_text_from_pdf(args.file)
        if not text.strip():
            print("❌ Could not extract text from the PDF.")
            sys.exit(1)
    elif args.text:
        text = args.text
    else:
        # Demo mode: use a sample text
        print("\n💡 No input provided. Running in demo mode with sample text...\n")
        text = "Experienced Python developer with skills in machine learning, deep learning, TensorFlow, data analysis, pandas, scikit-learn, and neural networks."

    # Predict
    print(f"\n📝 Resume Text Preview:\n   {text[:200]}...\n")
    category, scores = predict_category(model, text)

    print(f"🎯 Predicted Category : {category}")
    print(f"\n📊 Confidence Scores:")
    for cat, score in scores.items():
        bar = "█" * int(score * 20)
        print(f"   {cat:<20} {score*100:5.1f}%  {bar}")


if __name__ == "__main__":
    main()
