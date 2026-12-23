Test set: 5200 articles

| Model | Train accuracy | Test accuracy | F1 (unreliable) |
|---|---|---|---|
| Logistic Regression | 1.000 | 0.981 | 0.981 |
| Multinomial Naive Bayes | 0.911 | 0.822 | 0.784 |

Best model: Logistic Regression

```
              precision    recall  f1-score   support

    reliable      0.973     0.988     0.981      2597
  unreliable      0.988     0.973     0.981      2603

    accuracy                          0.981      5200
   macro avg      0.981     0.981     0.981      5200
weighted avg      0.981     0.981     0.981      5200
```
