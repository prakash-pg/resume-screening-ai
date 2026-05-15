"""
preprocess.py
-------------
This file handles:
1. Extracting text from PDF resumes
2. Cleaning the extracted text
"""

import re
import string
import PyPDF2
import io


def extract_text_from_pdf(pdf_path):
    """
    Reads a PDF file and extracts all the text from it.
    
    Args:
        pdf_path: Path to the PDF file (e.g. "data/sample_resumes/john.pdf")
    
    Returns:
        A single string containing all the text in the PDF
    """
    text = ""
    try:
        with open(pdf_path, "rb") as pdf_file:
            reader = PyPDF2.PdfReader(pdf_file)
            for page in reader.pages:
                text += page.extract_text() or ""
    except Exception as e:
        print(f"Error reading PDF: {e}")
    return text


def extract_text_from_uploaded_file(uploaded_file):
    """
    Extracts text from an uploaded file object (used in Streamlit app).
    
    Args:
        uploaded_file: File object from Streamlit's file_uploader
    
    Returns:
        A single string containing all the text
    """
    text = ""
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(uploaded_file.read()))
        for page in reader.pages:
            text += page.extract_text() or ""
    except Exception as e:
        print(f"Error reading uploaded file: {e}")
    return text


def clean_text(text):
    """
    Cleans raw text extracted from a resume.
    Steps:
    - Convert to lowercase
    - Remove URLs
    - Remove email addresses
    - Remove punctuation and special characters
    - Remove extra whitespace
    
    Args:
        text: Raw string text
    
    Returns:
        Cleaned string text
    """
    # Lowercase
    text = text.lower()

    # Remove URLs (e.g. https://linkedin.com/in/...)
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove email addresses (e.g. john@gmail.com)
    text = re.sub(r'\S+@\S+', '', text)

    # Remove punctuation and special characters
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def preprocess(text):
    """
    Full pipeline: clean the text.
    
    Args:
        text: Raw resume text
    
    Returns:
        Cleaned text ready for the ML model
    """
    return clean_text(text)
