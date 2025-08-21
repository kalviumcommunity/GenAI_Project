📰 Fake News Detector – Introduction

In today’s digital world, information spreads faster than ever before. Unfortunately, this also includes false or misleading news that can influence public opinion, create panic, or spread misinformation.


The Fake News Detector is an AI-powered application designed to automatically identify whether a news article is real or fake based on its content.


This project leverages Natural Language Processing (NLP) and Machine Learning to analyze the textual content of news headlines and articles. The model is trained on a labeled dataset of both real and fake news, enabling it to learn patterns, writing styles, and keywords associated with misinformation.


Key Features:


Preprocesses and cleans raw news text for better model accuracy.


Uses TF-IDF Vectorization to convert text into numerical features.


Trains a classification model (e.g., Logistic Regression, Naïve Bayes, or Random Forest) for prediction.


Provides a simple interface to check if a news article is fake or real.


By combining AI with information integrity, this project aims to combat the spread of misinformation and contribute to a more reliable online news ecosystem.


📰 Fake News Detector

A Machine Learning + Streamlit Web App that detects whether a news article is Real or Fake.
It uses Natural Language Processing (NLP) techniques and a Logistic Regression model to classify news content.

🚀 Features

Preprocesses text with NLTK (tokenization, stopword removal, lemmatization).

Converts text into numerical features using TF-IDF Vectorization.

Trains a Logistic Regression classifier to predict FAKE vs REAL news.

Balances dataset to avoid model bias.

Provides a Streamlit web app where users can paste any news headline/article and get instant results.

🛠️ Workflow

Load Dataset

Reads Fake.csv and True.csv.

Labels them as FAKE or REAL.

Balances both categories for fairness.

Text Preprocessing

Lowercasing

Removing punctuation

Tokenization

Removing stopwords

Lemmatization

Feature Extraction

Uses TfidfVectorizer with max 5000 features.

Model Training & Evaluation

Train/Test split (80/20).

Train a Logistic Regression model.

Evaluate with accuracy score and classification report.

Prediction Function

Cleans and vectorizes new input.

Predicts using model with a 60% threshold for REAL news.

Returns prediction + confidence score.

Streamlit Web App

Input box to paste news text.

"Check" button to get prediction.

Displays FAKE/REAL with confidence.
