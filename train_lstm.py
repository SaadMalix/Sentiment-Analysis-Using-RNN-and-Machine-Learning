import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import json
from utils import clean_text
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
classification_report,
accuracy_score
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
Embedding,
Bidirectional,
LSTM,
Dense,
Dropout
)

from tensorflow.keras.callbacks import (
EarlyStopping,
ModelCheckpoint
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

y = encoder.fit_transform(
df["sentiment"]
)

print("Tokenizing Text...")

MAX_WORDS = 20000
MAX_LEN = 50

tokenizer = Tokenizer(
num_words=MAX_WORDS,
oov_token="<OOV>"
)

tokenizer.fit_on_texts(
df["text"]
)

sequences = tokenizer.texts_to_sequences(
df["text"]
)

X = pad_sequences(
sequences,
maxlen=MAX_LEN,
padding="post",
truncating="post"
)

print("Splitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.20,
random_state=42,
stratify=y
)

print("Building Bi-LSTM Model...")

model = Sequential()

model.add(
Embedding(
    input_dim=MAX_WORDS,
    output_dim=128
)
)

model.add(
Bidirectional(
LSTM(
128,
return_sequences=False
)
)
)

model.add(
Dropout(
0.5
)
)

model.add(
Dense(
64,
activation="relu"
)
)

model.add(
Dropout(
0.3
)
)

model.add(
Dense(
3,
activation="softmax"
)
)

model.compile(
optimizer="adam",
loss="sparse_categorical_crossentropy",
metrics=["accuracy"]
)

model.summary()

early_stop = EarlyStopping(
monitor="val_loss",
patience=3,
restore_best_weights=True
)

checkpoint = ModelCheckpoint(
"models/lstm_model.keras",
monitor="val_accuracy",
save_best_only=True
)

print("Training Model...")

history = model.fit(
X_train,
y_train,
validation_split=0.2,
epochs=10,
batch_size=64,
callbacks=[
early_stop,
checkpoint
]
)

print("Evaluating Model...")

loss, accuracy = model.evaluate(
X_test,
y_test
)

print(
"Test Accuracy:",
accuracy
)

predictions = model.predict(
X_test
)

predictions = np.argmax(
predictions,
axis=1
)

print(
classification_report(
y_test,
predictions
)
)

print("Saving Tokenizer...")

joblib.dump(
tokenizer,
"models/tokenizer.pkl"
)

joblib.dump(
encoder,
"models/encoder.pkl"
)

print("Creating Accuracy Graph...")

plt.figure(figsize=(8,5))

plt.plot(
history.history["accuracy"],
label="Training Accuracy"
)

plt.plot(
history.history["val_accuracy"],
label="Validation Accuracy"
)

plt.title(
"Bi-LSTM Accuracy"
)

plt.xlabel(
"Epoch"
)

plt.ylabel(
"Accuracy"
)

plt.legend()

plt.savefig(
"static/lstm_accuracy.png"
)

plt.close()

print("Creating Loss Graph...")

plt.figure(figsize=(8,5))

plt.plot(
history.history["loss"],
label="Training Loss"
)

plt.plot(
history.history["val_loss"],
label="Validation Loss"
)

plt.title(
"Bi-LSTM Loss"
)

plt.xlabel(
"Epoch"
)

plt.ylabel(
"Loss"
)

plt.legend()

plt.savefig(
"static/lstm_loss.png"
)

plt.close()

print("\nSaved Files:")

print(
"models/lstm_model.keras"
)

print(
"models/tokenizer.pkl"
)

print(
"static/lstm_accuracy.png"
)

print(
"static/lstm_loss.png"
)

print("\nTraining Complete")
with open(
    "models/lstm_results.json",
    "w"
) as f:

    json.dump(
        {
            "lstm_accuracy":
            float(accuracy) * 100
        },
        f
    )