# flask app for the fake news model
# run train.py once first so model/pipeline.joblib exists

import joblib
from flask import Flask, render_template, request

from src.preprocess import clean_text, combine_fields

app = Flask(__name__)
model = joblib.load("model/pipeline.joblib")

labels = {0: "Reliable", 1: "Unreliable"}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    title = request.form.get("title", "")
    author = request.form.get("author", "")
    text = request.form.get("maintext", "")

    if not title.strip() and not text.strip():
        return render_template("index.html", error="Please enter a title or the article text.")

    content = clean_text(combine_fields(title, author, text))
    label = int(model.predict([content])[0])
    prob = model.predict_proba([content])[0][label]

    return render_template(
        "index.html",
        result=labels[label],
        is_fake=(label == 1),
        confidence=f"{prob:.0%}",
        form=request.form,
    )


if __name__ == "__main__":
    app.run(port=8080)
