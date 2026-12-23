# trains the fake news model and saves it to model/pipeline.joblib
# usage: python train.py   (needs data/train.csv from kaggle)

import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocess import clean_text, combine_fields

data_path = sys.argv[1] if len(sys.argv) > 1 else "data/train.csv"

# label 1 = unreliable (fake), 0 = reliable
print("loading", data_path)
df = pd.read_csv(data_path).fillna("")
df["content"] = [clean_text(combine_fields(t, a, x)) for t, a, x in zip(df["title"], df["author"], df["text"])]
df = df[df["content"].str.strip() != ""]
print(len(df), "articles, labels:", df["label"].value_counts().to_dict())

# split first, then fit tfidf only on the train part (otherwise test data leaks in)
X_train, X_test, y_train, y_test = train_test_split(
    df["content"], df["label"], test_size=0.25, stratify=df["label"], random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(C=10, max_iter=1000),
    "Multinomial Naive Bayes": MultinomialNB(),
}

results = {}
for name, clf in models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)),
        ("clf", clf),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results[name] = {
        "pipe": pipe,
        "pred": pred,
        "train_acc": accuracy_score(y_train, pipe.predict(X_train)),
        "test_acc": accuracy_score(y_test, pred),
        "f1": f1_score(y_test, pred),
    }
    print(f"{name}: test acc {results[name]['test_acc']:.3f}, f1 {results[name]['f1']:.3f}")

# keep whichever model has the better f1
best_name = max(results, key=lambda n: results[n]["f1"])
best = results[best_name]

os.makedirs("model", exist_ok=True)
os.makedirs("reports", exist_ok=True)
joblib.dump(best["pipe"], "model/pipeline.joblib")

ConfusionMatrixDisplay.from_predictions(y_test, best["pred"], display_labels=["reliable", "unreliable"], cmap="Blues")
plt.title(best_name)
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png", dpi=150)

# write a small results file to paste into the readme
with open("reports/metrics.md", "w") as f:
    f.write(f"Test set: {len(X_test)} articles\n\n")
    f.write("| Model | Train accuracy | Test accuracy | F1 (unreliable) |\n|---|---|---|---|\n")
    for name, r in results.items():
        f.write(f"| {name} | {r['train_acc']:.3f} | {r['test_acc']:.3f} | {r['f1']:.3f} |\n")
    f.write(f"\nBest model: {best_name}\n\n```\n")
    f.write(classification_report(y_test, best["pred"], target_names=["reliable", "unreliable"], digits=3))
    f.write("```\n")

print("saved model/pipeline.joblib, best model:", best_name)
