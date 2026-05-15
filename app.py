from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load model & data
model = joblib.load("disease_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
remedies_data = pd.read_csv("home_remedies.csv")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    symptoms = request.form["symptoms"]
    vectorized = vectorizer.transform([symptoms])
    disease = model.predict(vectorized)[0]
    confidence = round(np.max(model.predict_proba(vectorized)) * 100, 2)
    
    remedy = remedies_data[remedies_data["disease"] == disease].iloc[0]
    
    return render_template(
        "result.html",
        disease=disease,
        confidence=confidence,
        remedy=remedy["remedy"],
        severity=remedy["severity"]
    )

if __name__ == "__main__":
    app.run(debug=True)