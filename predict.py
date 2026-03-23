import joblib
import re

# Load saved model
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

# Take input from user
news = input("Enter news text: ")

news = clean_text(news)

news = vectorizer.transform([news])

prediction = model.predict(news)

if prediction[0] == 1:
    print("Real News")
else:
    print("Fake News")