from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

@app.route("/", methods=["GET","POST"])
def home():

    prediction = None
    confidence = None

    if request.method == "POST":

        news = request.form["news"]

        news = clean_text(news)

        news_vec = vectorizer.transform([news])

        result = model.predict(news_vec)[0]
        prob = model.predict_proba(news_vec).max()

        confidence = round(prob*100,2)

        if result == 1:
            prediction = "Real News"
        else:
            prediction = "Fake News"

    return render_template("index.html",
                           prediction=prediction,
                           confidence=confidence)

if __name__ == "__main__":
    app.run(debug=True)