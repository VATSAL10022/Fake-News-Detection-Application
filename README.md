# 📰 Fake News Detection

A machine-learning web app that classifies a news article as **reliable** or **unreliable** from its title, author and body text. It uses NLP preprocessing, TF-IDF features and a Logistic Regression model, served through a Flask web app.

![App screenshot](static/screenshot.png) <!-- add a screenshot of the running app here -->

## Problem
Misleading articles spread quickly online, and checking them by hand doesn't scale. This project builds a text classifier that flags articles likely to be unreliable, as a first-pass filter.

## Dataset
- **Source:** [Kaggle – Fake News competition](https://www.kaggle.com/c/fake-news/data)
- **Size:** 20,800 labelled training articles (fields: `title`, `author`, `text`, `label`)
- **Label:** `1` = unreliable, `0` = reliable
- **Missing values:** 558 titles, 1,957 authors and 39 texts were empty and were filled with blanks.

The raw data is not stored in this repo. Download `train.csv` from Kaggle into `fake-news/`.

## Approach
1. **Feature building:** title, author and text were combined into one field.
2. **Cleaning:** punctuation removed with regex, then tokenised (NLTK). Stop words removed and words lemmatised (WordNet).
3. **Vectorising:** bag-of-words counts → TF-IDF (L2-normalised), giving 220k features.
4. **Modelling:** 75/25 train/test split (`random_state=0`). Two models compared.
5. **Deployment:** the final `CountVectorizer → TfidfTransformer → LogisticRegression` pipeline is saved with `joblib` and served by a Flask app.

## Results (5,200-article held-out test set)

| Model | Train accuracy | Test accuracy |
|---|---|---|
| **Logistic Regression** | 1.00 | **0.98** |
| Multinomial Naive Bayes | 0.88 | 0.83 |

Logistic Regression, per class:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Unreliable (1) | 0.97 | 0.98 | 0.98 |
| Reliable (0) | 0.98 | 0.97 | 0.98 |

Confusion matrix (Logistic Regression):

|  | Predicted reliable | Predicted unreliable |
|---|---|---|
| **Actual reliable** | 2,494 | 70 |
| **Actual unreliable** | 45 | 2,591 |

Naive Bayes reached high precision on reliable news but missed 853 unreliable articles, which is why Logistic Regression was chosen.

## Project structure
```
├── app.py                 # Flask app (routes: / and /api)
├── feature.py             # input preprocessing helpers
├── pipeline.sav           # trained scikit-learn pipeline
├── fakenews_AI.ipynb      # EDA, preprocessing, modelling
├── templates/index.html   # input form
├── static/                # CSS and images
└── requirements.txt
```

## How to run
```bash
git clone https://github.com/VATSAL10022/Fake-News-Detection-Application.git
cd Fake-News-Detection-Application
pip install -r requirements.txt
python app.py
```
Open http://localhost:8080, then paste a title, author and article text.

## Limitations and next steps
- Training accuracy of 1.00 suggests some overfitting. Next, tune regularisation (`C`) with cross-validation.
- The model learns word patterns from one dataset (mostly 2016 US news), so it may not generalise to new topics.
- Planned: try a transformer model (e.g. DistilBERT), add explainability (top words behind each prediction), and deploy on Streamlit Cloud or Render.

## Tech stack
Python · Pandas · NumPy · NLTK · scikit-learn · Flask · Matplotlib · Seaborn · WordCloud
