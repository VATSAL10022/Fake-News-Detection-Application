# text cleaning used by both train.py and app.py
# (keeping it in one place so the app cleans text exactly like training did)

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# download nltk data the first time
for name, path in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(name, quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def combine_fields(title, author, text):
    return " ".join(str(x or "") for x in [title, author, text])


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    words = [w for w in text.split() if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)
