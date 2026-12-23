# flask app for the fake news model (run train.py first)

import json
import re

import joblib
from flask import Flask, jsonify, render_template, request
from markupsafe import Markup, escape

from src.preprocess import clean_text, combine_fields, lemmatizer

app = Flask(__name__)
model = joblib.load("model/pipeline.joblib")

# two articles from the test set so people can try the app quickly
with open("examples.json", encoding="utf-8") as f:
    examples = json.load(f)


def predict(title, author, text):
    content = clean_text(combine_fields(title, author, text))
    fake_prob = float(model.predict_proba([content])[0][1])

    # words that pushed the result each way = tfidf weight * model coefficient
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = tfidf.transform([content])
    idx = x.nonzero()[1]
    scores = sorted(zip(x.toarray()[0][idx] * clf.coef_[0][idx], tfidf.get_feature_names_out()[idx]))

    return {
        "label": "Unreliable" if fake_prob >= 0.5 else "Reliable",
        "fake_prob": round(fake_prob * 100, 1),
        "fake_words": [w for s, w in scores[::-1][:8] if s > 0],
        "real_words": [w for s, w in scores[:8] if s < 0],
        "short": len(content.split()) < 50,  # trained on full articles, short text is less reliable
    }


def highlight(text, res):
    # mark the top words inside the article (red = fake side, green = real side)
    fake = set(" ".join(res["fake_words"]).split())
    real = set(" ".join(res["real_words"]).split())
    out = ""
    for word in re.split(r"(\W+)", text):
        w = lemmatizer.lemmatize(word.lower())
        safe = str(escape(word))  # str() so the <mark> tags below don't get escaped too
        if w in fake:
            out += f'<mark class="red">{safe}</mark>'
        elif w in real:
            out += f'<mark class="green">{safe}</mark>'
        else:
            out += safe
    return Markup(out)


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        # /?example=real or /?example=fake fills the form with a sample
        return render_template("index.html", form=examples.get(request.args.get("example"), {}))

    f = request.form
    if not (f.get("title", "").strip() or f.get("text", "").strip()):
        return render_template("index.html", form=f, error="Please enter a title or the article text.")

    res = predict(f.get("title"), f.get("author"), f.get("text"))
    marked = highlight(f.get("text") or f.get("title"), res)
    return render_template("index.html", form=f, res=res, marked=marked)


@app.route("/api/predict", methods=["POST"])
def api():
    d = request.get_json(silent=True) or {}
    if not (d.get("title") or d.get("text")):
        return jsonify(error="send a title or text"), 400
    return jsonify(predict(d.get("title", ""), d.get("author", ""), d.get("text", "")))


if __name__ == "__main__":
    app.run(port=8080)
