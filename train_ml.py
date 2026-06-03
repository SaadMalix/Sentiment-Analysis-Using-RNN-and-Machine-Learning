import pandas as pd
import joblib
import json
from utils import clean_text

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
accuracy_score,
precision_score,
recall_score,
f1_score,
classification_report,
confusion_matrix
)

print("Loading Dataset...")

df = pd.read_csv(
    "dataset/train.csv",
    encoding="latin1"
)

df = df[
["text", "sentiment"]
]

df.dropna(inplace=True)

print("Cleaning Text...")

df["text"] = df["text"].apply(
clean_text
)

print("Encoding Labels...")

encoder = LabelEncoder()

df["sentiment"] = encoder.fit_transform(
df["sentiment"]
)

X = df["text"]

y = df["sentiment"]

print("Splitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.20,
random_state=42,
stratify=y
)

print("Creating TF-IDF Features...")

vectorizer = TfidfVectorizer(
max_features=20000,
ngram_range=(1, 2),
stop_words="english",
min_df=2,
sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(
X_train
)

X_test_tfidf = vectorizer.transform(
X_test
)

print("\n==============================")
print("LOGISTIC REGRESSION")
print("==============================")

logistic_model = LogisticRegression(
max_iter=3000,
class_weight="balanced"
)

logistic_model.fit(
X_train_tfidf,
y_train
)

lr_pred = logistic_model.predict(
X_test_tfidf
)

print(
"Accuracy:",
accuracy_score(
y_test,
lr_pred
)
)

print(
"Precision:",
precision_score(
y_test,
lr_pred,
average="weighted"
)
)

print(
"Recall:",
recall_score(
y_test,
lr_pred,
average="weighted"
)
)

print(
"F1 Score:",
f1_score(
y_test,
lr_pred,
average="weighted"
)
)

print(
classification_report(
y_test,
lr_pred
)
)

print("\n==============================")
print("SVM")
print("==============================")

svm_model = LinearSVC(
C=2.0,
class_weight="balanced"
)

svm_model.fit(
X_train_tfidf,
y_train
)

svm_pred = svm_model.predict(
X_test_tfidf
)

print(
"Accuracy:",
accuracy_score(
y_test,
svm_pred
)
)

print(
"Precision:",
precision_score(
y_test,
svm_pred,
average="weighted"
)
)

print(
"Recall:",
recall_score(
y_test,
svm_pred,
average="weighted"
)
)

print(
"F1 Score:",
f1_score(
y_test,
svm_pred,
average="weighted"
)
)

print(
classification_report(
y_test,
svm_pred
)
)

print("\nSaving Models...")

joblib.dump(
logistic_model,
"models/logistic_model.pkl"
)

joblib.dump(
svm_model,
"models/svm_model.pkl"
)

joblib.dump(
vectorizer,
"models/tfidf.pkl"
)

joblib.dump(
encoder,
"models/encoder.pkl"
)

print("\nModels Saved Successfully")

print("\nSaved Files:")

print("models/logistic_model.pkl")
print("models/svm_model.pkl")
print("models/tfidf.pkl")
print("models/encoder.pkl")

results = {

    "logistic_accuracy":

        float(
            accuracy_score(
                y_test,
                lr_pred
            )
        ) * 100,

    "svm_accuracy":

        float(
            accuracy_score(
                y_test,
                svm_pred
            )
        ) * 100
}

with open(
    "models/ml_results.json",
    "w"
) as f:

    json.dump(
        results,
        f
    )