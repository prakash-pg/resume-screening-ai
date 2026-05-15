"""
train.py
--------
Trains the Resume Screening model and saves it to disk.

How it works:
1. Load resume data (text + job category label)
2. Split into training and testing sets
3. Train the model
4. Evaluate accuracy
5. Save the trained model as a .pkl file
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Add parent directory to path so we can import from src/
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import preprocess
from src.model import build_model


# ──────────────────────────────────────────────
# SAMPLE DATASET
# In a real project, you would load thousands of
# real resumes. Here we use sample data to
# demonstrate how the system works.
# ──────────────────────────────────────────────
SAMPLE_DATA = [
    # Data Science resumes
    ("Experienced data scientist skilled in Python, machine learning, pandas, numpy, scikit-learn, deep learning, TensorFlow, neural networks, data analysis, statistics, SQL, data visualization, matplotlib, Jupyter notebooks", "Data Science"),
    ("Data analyst with expertise in Python, R, statistical modeling, regression analysis, hypothesis testing, data wrangling, machine learning algorithms, feature engineering, model evaluation", "Data Science"),
    ("Machine learning engineer proficient in PyTorch, TensorFlow, computer vision, NLP, model deployment, MLOps, Docker, cloud platforms, AWS SageMaker, data pipelines", "Data Science"),
    ("AI researcher with publications in deep learning, convolutional neural networks, transformers, BERT, GPT, natural language processing, image classification, object detection", "Data Science"),
    ("Data science professional with experience in predictive modeling, A/B testing, business intelligence, Tableau, Power BI, SQL databases, ETL pipelines, big data, Spark", "Data Science"),

    # Web Development resumes
    ("Full stack web developer experienced in React, JavaScript, Node.js, HTML, CSS, REST APIs, MongoDB, Express.js, Git, responsive design, TypeScript, Redux", "Web Development"),
    ("Frontend developer skilled in Vue.js, Angular, CSS frameworks, Bootstrap, Tailwind, webpack, performance optimization, cross-browser compatibility, UI/UX design", "Web Development"),
    ("Backend developer proficient in Django, Flask, Python, PostgreSQL, MySQL, RESTful APIs, microservices, Docker, Kubernetes, cloud deployment, AWS, Linux", "Web Development"),
    ("Web developer with expertise in PHP, Laravel, WordPress, JavaScript, jQuery, HTML5, CSS3, database design, web security, e-commerce development", "Web Development"),
    ("Full stack engineer experienced in MERN stack, GraphQL, authentication, JWT, OAuth, CI/CD pipelines, agile development, test driven development", "Web Development"),

    # Cybersecurity resumes
    ("Cybersecurity analyst with skills in penetration testing, ethical hacking, network security, firewall configuration, intrusion detection, SIEM, vulnerability assessment", "Cybersecurity"),
    ("Security engineer experienced in threat analysis, incident response, malware analysis, digital forensics, encryption, PKI, identity access management, zero trust", "Cybersecurity"),
    ("Information security professional with expertise in ISO 27001, CISSP, compliance, risk management, security auditing, GDPR, data privacy, security policies", "Cybersecurity"),
    ("Network security specialist skilled in Cisco, firewalls, VPN, IDS/IPS, SIEM tools, Splunk, threat intelligence, SOC operations, vulnerability scanning, Nessus", "Cybersecurity"),
    ("Ethical hacker certified in CEH, OSCP with experience in web application security, SQL injection, XSS, OWASP top 10, bug bounty programs, red teaming", "Cybersecurity"),

    # IoT resumes
    ("IoT engineer with experience in Arduino, Raspberry Pi, ESP8266, MQTT protocol, sensor integration, embedded systems, firmware development, wireless communication", "IoT"),
    ("Embedded systems developer skilled in C, C++, microcontrollers, RTOS, Bluetooth, Zigbee, LoRa, edge computing, smart home automation, industrial IoT", "IoT"),
    ("IoT solutions architect experienced in AWS IoT, Azure IoT Hub, device management, cloud connectivity, data pipelines, real-time monitoring, smart agriculture", "IoT"),
    ("Hardware engineer with IoT expertise in PCB design, sensor networks, GPS tracking, energy harvesting, wearable devices, healthcare IoT, smart city solutions", "IoT"),
    ("IoT developer proficient in Python, Node-RED, Kafka, time series databases, InfluxDB, Grafana dashboards, predictive maintenance, industrial automation", "IoT"),

    # HR resumes
    ("HR professional with expertise in talent acquisition, recruitment, employee onboarding, performance management, payroll, labor laws, HRIS systems, organizational development", "HR"),
    ("Human resources manager skilled in workforce planning, compensation and benefits, training and development, employee relations, conflict resolution, HR policies", "HR"),
    ("Recruiter experienced in sourcing candidates, LinkedIn recruiting, job portals, applicant tracking systems, interviewing, employer branding, diversity hiring", "HR"),
    ("HR generalist with knowledge of employment law, compliance, HR analytics, succession planning, culture building, employee engagement, exit interviews", "HR"),
    ("Talent management specialist experienced in competency frameworks, leadership development, learning management systems, e-learning, HR strategy, change management", "HR"),
]


def load_data():
    """Creates a DataFrame from our sample data."""
    df = pd.DataFrame(SAMPLE_DATA, columns=["resume_text", "category"])
    print(f"✅ Loaded {len(df)} resumes across {df['category'].nunique()} categories")
    print(f"   Categories: {df['category'].unique().tolist()}")
    return df


def train():
    """Main training function."""

    print("\n🚀 Starting Resume Screening Model Training...\n")

    # ── Step 1: Load Data ──────────────────────────────────
    df = load_data()

    # ── Step 2: Preprocess Text ────────────────────────────
    print("\n🔄 Preprocessing resume texts...")
    df["cleaned_text"] = df["resume_text"].apply(preprocess)

    # ── Step 3: Split Data ─────────────────────────────────
    # 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned_text"],
        df["category"],
        test_size=0.2,
        random_state=42,
        stratify=df["category"]   # ensures equal class distribution
    )
    print(f"   Training samples : {len(X_train)}")
    print(f"   Testing samples  : {len(X_test)}")

    # ── Step 4: Build & Train Model ────────────────────────
    print("\n🤖 Training model...")
    model = build_model(classifier="random_forest")
    model.fit(X_train, y_train)
    print("   Model trained successfully!")

    # ── Step 5: Evaluate ───────────────────────────────────
    print("\n📊 Evaluating model on test data...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n   ✅ Accuracy: {accuracy * 100:.2f}%\n")
    print("   Detailed Report:")
    print(classification_report(y_test, y_pred))

    # ── Step 6: Save Model ─────────────────────────────────
    os.makedirs("models", exist_ok=True)
    model_path = "models/resume_screening_model.pkl"
    joblib.dump(model, model_path)
    print(f"💾 Model saved to: {model_path}")
    print("\n✅ Training complete! You can now run: streamlit run app.py")


if __name__ == "__main__":
    train()
