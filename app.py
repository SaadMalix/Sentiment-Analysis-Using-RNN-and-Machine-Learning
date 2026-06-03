from flask import Flask, render_template, request
import json
import pandas as pd
import numpy as np
import joblib

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from utils import (
    clean_text,
    detect_category,
    detect_aspects,
    sentiment_color
)

app = Flask(__name__)

print("Loading Models...")

logistic_model = joblib.load("models/logistic_model.pkl")
svm_model = joblib.load("models/svm_model.pkl")
tfidf = joblib.load("models/tfidf.pkl")
encoder = joblib.load("models/encoder.pkl")
tokenizer = joblib.load("models/tokenizer.pkl")

lstm_model = load_model(
    "models/lstm_model.keras"
)

with open("models/ml_results.json") as f:
    ml_results = json.load(f)

with open("models/lstm_results.json") as f:
    lstm_results = json.load(f)

MAX_LEN = 50

print("Loading Dataset...")

df = pd.read_csv(
    "dataset/train.csv",
    encoding="latin1"
)

df = df[["text", "sentiment"]]
df.dropna(inplace=True)

positive_reviews = (
    df[df["sentiment"] == "positive"]["text"]
    .sample(
        min(
            20,
            len(df[df["sentiment"] == "positive"])
        )
    )
    .tolist()
)

negative_reviews = (
    df[df["sentiment"] == "negative"]["text"]
    .sample(
        min(
            20,
            len(df[df["sentiment"] == "negative"])
        )
    )
    .tolist()
)

neutral_reviews = (
    df[df["sentiment"] == "neutral"]["text"]
    .sample(
        min(
            20,
            len(df[df["sentiment"] == "neutral"])
        )
    )
    .tolist()
)

suggestion_reviews = []
complaint_reviews = []

for review in df["text"]:

    category = detect_category(review)

    if category == "Suggestion":
        suggestion_reviews.append(review)

    if category == "Complaint":
        complaint_reviews.append(review)

suggestion_reviews = suggestion_reviews[:20]
complaint_reviews = complaint_reviews[:20]


def predict_logistic(text):

    cleaned = clean_text(text)

    vector = tfidf.transform([cleaned])

    prediction = logistic_model.predict(vector)[0]

    label = encoder.inverse_transform(
        [prediction]
    )[0]

    return label


def predict_svm(text):

    cleaned = clean_text(text)

    vector = tfidf.transform([cleaned])

    prediction = svm_model.predict(vector)[0]

    label = encoder.inverse_transform(
        [prediction]
    )[0]

    return label


def predict_lstm(text):

    cleaned = clean_text(text)

    sequence = tokenizer.texts_to_sequences(
        [cleaned]
    )

    sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post"
    )

    prediction = lstm_model.predict(
        sequence,
        verbose=0
    )

    predicted_class = np.argmax(
        prediction
    )

    confidence = round(
        float(np.max(prediction)) * 100,
        2
    )

    label = encoder.inverse_transform(
        [predicted_class]
    )[0]

    return label, confidence


@app.route("/", methods=["GET", "POST"])
def home():

    sentiment = None
    confidence = None
    category = None
    cleaned_text = None
    aspects = {}
    color = "orange"

    if request.method == "POST":

        user_text = request.form["text"]
        selected_model = request.form["model"]

        cleaned_text = clean_text(
            user_text
        )

        category = detect_category(
            user_text
        )

        aspects = detect_aspects(
            user_text
        )

        if selected_model == "logistic":

            sentiment = predict_logistic(
                user_text
            )

            confidence = "N/A"

        elif selected_model == "svm":

            sentiment = predict_svm(
                user_text
            )

            confidence = "N/A"

        else:

            sentiment, confidence = (
                predict_lstm(
                    user_text
                )
            )

        color = sentiment_color(
            sentiment
        )

    return render_template(
        "index.html",
        sentiment=sentiment,
        confidence=confidence,
        category=category,
        cleaned_text=cleaned_text,
        aspects=aspects,
        color=color
    )


@app.route("/dashboard")
def dashboard():

    total_reviews = len(df)

    positive_count = len(
        df[df["sentiment"] == "positive"]
    )

    negative_count = len(
        df[df["sentiment"] == "negative"]
    )

    neutral_count = len(
        df[df["sentiment"] == "neutral"]
    )

    return render_template(
        "dashboard.html",
        total_reviews=total_reviews,
        positive_count=positive_count,
        negative_count=negative_count,
        neutral_count=neutral_count
    )


@app.route("/categories")
def categories():

    return render_template(
        "categories.html",
        positive_reviews=positive_reviews,
        negative_reviews=negative_reviews,
        neutral_reviews=neutral_reviews,
        suggestion_reviews=suggestion_reviews,
        complaint_reviews=complaint_reviews
    )


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/libraries")
def libraries():
    return render_template("libraries.html")


@app.route("/detail")
def detail():
    return render_template("detail.html")


@app.route("/model-comparison")
def model_comparison():

    return render_template(
        "comparison.html",
        logistic_accuracy=round(
            ml_results["logistic_accuracy"],
            2
        ),
        svm_accuracy=round(
            ml_results["svm_accuracy"],
            2
        ),
        lstm_accuracy=round(
            lstm_results["lstm_accuracy"],
            2
        )
    )


if __name__ == "__main__":

    app.run(
        debug=True
    )