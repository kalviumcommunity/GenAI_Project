# app.py
import pandas as pd
import numpy as np
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import streamlit as st

# Download NLTK resources
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

# -------------------------
# 1. Load Dataset
# -------------------------
fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

fake["label"] = "FAKE"
true["label"] = "REAL"

# Balance dataset (equal FAKE/REAL)
min_len = min(len(fake), len(true))
fake_balanced = fake.sample(min_len, random_state=42)
true_balanced = true.sample(min_len, random_state=42)
df = pd.concat([fake_balanced, true_balanced], axis=0).reset_index(drop=True)

# Combine title + text
df["content"] = df["title"].astype(str) + " " + df["text"].astype(str)

# -------------------------
# 2. Text Preprocessing
# -------------------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    words = nltk.word_tokenize(text)
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)

df["clean_text"] = df["content"].apply(clean_text)

# -------------------------
# 3. Vectorization
# -------------------------
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["clean_text"])
y = df["label"]

# -------------------------
# 4. Train/Test Split & Model Training
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(class_weight="balanced", max_iter=500)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("Training distribution:\n", y_train.value_counts())
print("Test distribution:\n", y_test.value_counts())
print("Prediction distribution:\n", pd.Series(y_pred).value_counts())

# -------------------------
# 5. Prediction Function
# -------------------------
def predict_news(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    proba = model.predict_proba(vectorized)[0]
    # index 0 = FAKE, index 1 = REAL
    pred = "REAL" if proba[1] > 0.6 else "FAKE"  # threshold set to 60%
    return pred, max(proba)

# -------------------------
# 6. Streamlit UI
# -------------------------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detector")
st.write("Paste a news headline or article and check if it's **Real** or **Fake**.")

user_input = st.text_area("Enter news article:")

if st.button("Check"):
    if user_input.strip() == "":
        st.warning("Please enter some text to check.")
    else:
        result, probability = predict_news(user_input)
        st.subheader(f"Prediction: {result}")
        st.write(f"Confidence: {probability:.2f}")
