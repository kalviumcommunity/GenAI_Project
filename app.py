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
from sklearn.metrics.pairwise import cosine_similarity
from numpy.linalg import norm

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

# -------------------------
# 5. Prediction Function
# -------------------------
def predict_news(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    proba = model.predict_proba(vectorized)[0]
    pred = "REAL" if proba[1] > 0.6 else "FAKE"  # threshold at 60%
    return pred, max(proba)

# -------------------------
# 6. Embeddings & Similarity
# -------------------------
def get_embedding(text):
    """Simple embedding: use TF-IDF vector as embedding"""
    cleaned = clean_text(text)
    return vectorizer.transform([cleaned]).toarray()[0]

def compute_similarities(text1, text2):
    v1, v2 = get_embedding(text1), get_embedding(text2)
    cos_sim = cosine_similarity([v1], [v2])[0][0]
    l2_dist = np.linalg.norm(v1 - v2)
    dot_prod = np.dot(v1, v2) / (norm(v1) * norm(v2))
    return cos_sim, l2_dist, dot_prod

# -------------------------
# 7. Prompting Examples
# -------------------------
def zero_shot_prompt(text):
    return f"Classify this news as FAKE or REAL:\n{text}"

def one_shot_prompt(text):
    example = "Example: 'Aliens invaded New York' → FAKE"
    return f"{example}\nNow classify:\n{text}"

def multi_shot_prompt(text):
    examples = (
        "Example1: 'COVID vaccines are safe and effective' → REAL\n"
        "Example2: 'Politician cloned into robot' → FAKE\n"
    )
    return f"{examples}Now classify:\n{text}"

def chain_of_thought_prompt(text):
    return f"Step-by-step reasoning to decide if this news is FAKE or REAL:\n{text}"

def dynamic_prompt(text, style="strict"):
    if style == "strict":
        return f"Strict classification required:\n{text}"
    else:
        return f"Creative explanation of why this is FAKE or REAL:\n{text}"

# -------------------------
# 8. Streamlit UI
# -------------------------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

st.title("📰 Fake News Detector with AI Concepts")

tab1, tab2, tab3 = st.tabs(["News Detector", "Similarity Check", "Prompting Demo"])

# Tab 1: Fake News Detection
with tab1:
    st.header("Detect Fake News")
    user_input = st.text_area("Enter news article:")

    if st.button("Check"):
        if user_input.strip() == "":
            st.warning("Please enter some text to check.")
        else:
            result, probability = predict_news(user_input)
            st.subheader(f"Prediction: {result}")
            st.write(f"Confidence: {probability:.2f}")

# Tab 2: Similarity
with tab2:
    st.header("Text Similarity (Embeddings)")
    text1 = st.text_area("Text 1:")
    text2 = st.text_area("Text 2:")

    if st.button("Compare"):
        if text1.strip() and text2.strip():
            cos, l2, dot = compute_similarities(text1, text2)
            st.write(f"**Cosine Similarity:** {cos:.4f}")
            st.write(f"**L2 Distance:** {l2:.4f}")
            st.write(f"**Dot Product Similarity:** {dot:.4f}")
        else:
            st.warning("Please enter both texts.")

# Tab 3: Prompting Techniques
with tab3:
    st.header("Prompting Examples")
    prompt_text = st.text_area("Enter text for prompting:")

    if st.button("Generate Prompts"):
        if prompt_text.strip():
            st.subheader("Zero-shot")
            st.code(zero_shot_prompt(prompt_text))
            
            st.subheader("One-shot")
            st.code(one_shot_prompt(prompt_text))
            
            st.subheader("Multi-shot")
            st.code(multi_shot_prompt(prompt_text))
            
            st.subheader("Chain of Thought")
            st.code(chain_of_thought_prompt(prompt_text))
            
            st.subheader("Dynamic Prompting (Strict)")
            st.code(dynamic_prompt(prompt_text, "strict"))
            
            st.subheader("Dynamic Prompting (Creative)")
            st.code(dynamic_prompt(prompt_text, "creative"))
        else:
            st.warning("Please enter text to test prompting.")
