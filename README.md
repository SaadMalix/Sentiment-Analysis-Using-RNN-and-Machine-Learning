# SentimentIQ

Artificial Neural Networks & Machine Learning Based Sentiment Analysis System

Developed By:
Muhammad Saad Malik

University:
SZABIST Islamabad

Course:
Artificial Neural Networks & Machine Learning Lab

---

# Project Overview

SentimentIQ is a hybrid Sentiment Analysis Web Application that combines:

* Machine Learning
* Artificial Neural Networks
* Natural Language Processing
* Data Visualization

The system analyzes textual data such as:

* Product Reviews
* Customer Feedback
* Tweets
* Social Media Posts
* Online Opinions

and classifies them into:

* Positive
* Negative
* Neutral

The application also performs:

* Complaint Detection
* Suggestion Detection
* Query Identification
* Aspect Based Analysis

---

# Project Objectives

The main objectives of this project are:

* Brand Reputation Analysis
* Customer Feedback Monitoring
* Complaint Detection
* Suggestion Mining
* Product Review Classification
* Customer Support Prioritization
* Sentiment Analytics

---

# Dataset

Dataset Used:

Tweet Sentiment Dataset

Rows:

27481

Classes:

Positive

Negative

Neutral

Columns Used:

* text
* sentiment

Additional Columns Available:

* Country
* Age of User
* Time of Tweet

---

# Machine Learning Models

## Logistic Regression

Feature Extraction:

TF-IDF

Purpose:

Baseline Machine Learning classifier

Advantages:

* Fast
* Lightweight
* Easy to train

---

## Support Vector Machine (SVM)

Feature Extraction:

TF-IDF

Purpose:

High accuracy sentiment classification

Advantages:

* Excellent text classification
* High performance

---

# Artificial Neural Network

## Bidirectional LSTM

Architecture:

Embedding Layer

↓

Bidirectional LSTM

↓

Dropout

↓

Dense Layer

↓

Softmax Output

Purpose:

Deep Learning based sentiment classification

Advantages:

* Learns contextual relationships
* Better sequence understanding
* Handles long text dependencies

---

# Features

## Sentiment Classification

Predicts:

* Positive
* Negative
* Neutral

---

## Complaint Detection

Example:

Input:

The battery is terrible.

Output:

Complaint

---

## Suggestion Detection

Example:

Input:

The battery should be improved.

Output:

Suggestion

---

## Query Detection

Example:

Input:

Can I get a replacement?

Output:

Query

---

## Aspect Based Sentiment Analysis

Example:

Input:

Battery is excellent but camera is poor.

Output:

Battery

Positive

Camera

Negative

---

## Dashboard Analytics

Provides:

* Total Reviews
* Positive Reviews
* Negative Reviews
* Neutral Reviews
* Sentiment Distribution Charts
* Model Comparison Charts

---

# Technologies Used

Backend

* Python
* Flask

Machine Learning

* Scikit-Learn
* TF-IDF
* Logistic Regression
* SVM

Deep Learning

* TensorFlow
* Keras
* Bidirectional LSTM

Data Processing

* Pandas
* NumPy
* NLTK
* Clean-Text

Visualization

* Chart.js
* Matplotlib

Frontend

* HTML
* CSS
* JavaScript

---

# Project Structure

SentimentIQ/

app.py

utils.py

train_ml.py

train_lstm.py

requirements.txt

README.md

dataset/

models/

templates/

static/

---

# Installation

Clone Project

git clone <repository_url>

Move To Project Directory

cd SentimentIQ

Install Dependencies

pip install -r requirements.txt

---

# Train Machine Learning Models

python train_ml.py

Saved Models:

models/logistic_model.pkl

models/svm_model.pkl

models/tfidf.pkl

models/encoder.pkl

---

# Train ANN Model

python train_lstm.py

Saved Files:

models/lstm_model.keras

models/tokenizer.pkl

static/lstm_accuracy.png

static/lstm_loss.png

---

# Run Application

python app.py

Open Browser

http://127.0.0.1:5000

---

# Pages

## Home

Analyze Sentiment

## Categories

Dataset Reviews

## Dashboard

Analytics

## Libraries

Used Technologies

## Details

Project Workflow

## About

Project Information

---

# Expected Accuracy

Logistic Regression

78% – 84%

Support Vector Machine

82% – 87%

Bidirectional LSTM

83% – 89%

---

# Future Improvements

* Transformer Models (BERT)
* RoBERTa Integration
* Real Time Twitter Analysis
* Multilingual Sentiment Analysis
* Word Cloud Visualization
* Advanced Aspect Extraction

---

# Author

Muhammad Saad Malik

BS Artificial Intelligence

SZABIST Islamabad

Artificial Neural Networks & Machine Learning Lab Project

---

# License

Educational Use Only
