# Fake News Detection

A web app that predicts whether a news article is reliable or unreliable, based on its title, author and text. I used NLP preprocessing with NLTK, TF-IDF features and a scikit-learn classifier, and built a small Flask app around the model.

![App screenshot](reports/screenshot.png)

## What the app does
- Predicts reliable / unreliable with a probability meter
- Shows the words that pushed the prediction each way (TF-IDF weight x model coefficient) and highlights them inside the article
- Two example articles from the test set (one real, one fake) to try it quickly
- Warns when the text is very short, since the model was trained on full articles
- Small JSON API at `/api/predict`

## Dataset
Kaggle Fake News competition: https://www.kaggle.com/c/fake-news/data

- 20,800 labelled articles with title, author, text and label
- label 1 = unreliable, 0 = reliable
- some titles, authors and texts were missing, so I filled them with empty strings

The csv is not in the repo because of its size. The Kaggle competition page doesn't open anymore, but the same `train.csv` is mirrored here: https://huggingface.co/datasets/KarthikaRajagopal/kaggle_fake_train (download `kaggle_fake_train.csv`, rename it to `train.csv` and put it in the `data` folder).

## How it works
1. Title, author and text are joined into one column.
2. The text is lowercased, punctuation and stop words are removed, and words are lemmatized (`src/preprocess.py`). The app uses the same function, so new articles are cleaned the same way as the training data.
3. The data is split 75/25 (stratified) before fitting TF-IDF, so the test set doesn't leak into training.
4. TF-IDF with unigrams and bigrams.
5. I compared Logistic Regression and Multinomial Naive Bayes and kept the one with the better F1 score.
6. The TF-IDF + model pipeline is saved with joblib and loaded by the Flask app, which shows the prediction with a confidence score.

## Results
Test set of 5,200 articles (see `reports/metrics.md`):

| Model | Train accuracy | Test accuracy | F1 (unreliable) |
|---|---|---|---|
| Logistic Regression | 1.000 | 0.981 | 0.981 |
| Multinomial Naive Bayes | 0.911 | 0.822 | 0.784 |

Logistic Regression did much better, so that's the model the app uses. Precision and recall are both around 97-99% for each class.

![Confusion matrix](reports/confusion_matrix.png)

## Project structure
- `app.py`: Flask app
- `train.py`: cleans the data, trains and compares the models, saves the model and reports
- `src/preprocess.py`: text cleaning used by both training and the app
- `notebooks/eda.ipynb`: exploration (missing values, label balance, word clouds)
- `templates/index.html`: the web page
- `examples.json`: the two sample articles
- `model/pipeline.joblib`: trained model
- `reports/`: metrics and confusion matrix

## Running it
```
pip install -r requirements.txt
python train.py      # only needed if you want to retrain, needs data/train.csv
python app.py
```
Then open http://localhost:8080 and paste an article.

API example:
```
curl -X POST localhost:8080/api/predict -H "Content-Type: application/json" -d "{\"title\": \"some headline\", \"text\": \"article text\"}"
```
It returns the label, the probability and the top words for each side.

## Limitations
- Train accuracy is 100%, so the model fits the training data very closely. The test score is still high, but it would be worth checking on news from other sources.
- The articles are mostly US news from around 2016, so the model may not work as well on newer topics.
- Things I'd like to try next: tuning C and the n-gram range with cross-validation, a transformer model like DistilBERT, and deploying the app online.

## Tech
Python, Pandas, NLTK, scikit-learn, Flask, Matplotlib, WordCloud
