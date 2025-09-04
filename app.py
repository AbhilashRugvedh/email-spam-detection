import os
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Get absolute path to models folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

# Load model and vectorizer
if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError("Model or vectorizer not found. Please run train.py first.")

model = pickle.load(open(MODEL_PATH, "rb"))
vectorizer = pickle.load(open(VECTORIZER_PATH, "rb"))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    email_text = request.form.get("email_text")
    if not email_text.strip():
        return render_template("index.html", result="⚠️ Please enter an email first")

    email_vec = vectorizer.transform([email_text])
    prediction = model.predict(email_vec)[0]
    result = "Spam" if prediction == 1 else "Ham"

    return render_template("index.html", email=email_text, result=result)


if __name__ == "__main__":
    app.run(debug=True)
