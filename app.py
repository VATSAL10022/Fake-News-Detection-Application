# flask app for the fake news model (run train.py first)

import joblib
from flask import Flask, jsonify, render_template, request

from src.preprocess import clean_text, combine_fields

app = Flask(__name__)
model = joblib.load("model/pipeline.joblib")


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


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        return render_template("index.html")
    f = request.form
    if not (f.get("title", "").strip() or f.get("text", "").strip()):
        return render_template("index.html", error="Please enter a title or the article text.")
    return render_template("index.html", res=predict(f.get("title"), f.get("author"), f.get("text")), form=f)


@app.route("/api/predict", methods=["POST"])
def api():
    d = request.get_json(silent=True) or {}
    if not (d.get("title") or d.get("text")):
        return jsonify(error="send a title or text"), 400
    return jsonify(predict(d.get("title", ""), d.get("author", ""), d.get("text", "")))


if __name__ == "__main__":
    app.run(port=8080)
