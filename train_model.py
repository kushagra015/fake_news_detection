import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Load dataset
data = pd.read_csv("data_set/IFND.csv", encoding="latin1")

print("Columns:", data.columns)
print("Unique labels:", data["Label"].unique())

# Use statement column as text
data["content"] = data["Statement"]

# Remove missing values
data = data.dropna(subset=["content","Label"])

# Clean label column
data["Label"] = data["Label"].astype(str).str.strip().str.lower()

# Convert labels to numbers
data["Label"] = data["Label"].map({
    "fake":0,
    "true":1
})

# Remove invalid rows
data = data.dropna(subset=["Label"])

# Features and target
X = data["content"]
y = data["Label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(stop_words="english")

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train_vec, y_train)

# Prediction
y_pred = model.predict(X_test_vec)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model trained successfully!")
