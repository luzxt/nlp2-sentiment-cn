# TF-IDF + LogisticRegression baseline

Trained on split_train.csv, C chosen on split_dev.csv, test evaluated once.

| view | best_C | dev_acc | dev_macroF1 | test_acc | test_macroF1 | train_sec |
|---|---|---|---|---|---|---|
| char_13 | 4 | 0.9434 | 0.9434 | 0.9360 | 0.9360 | 17.1 |
| word_12 | 4 | 0.9396 | 0.9396 | 0.9359 | 0.9359 | 8.0 |

Runtime: {"char_13": {"vectorize_sec": 8.8, "search_fit_sec": 7.7, "total_sec": 17.1}, "word_12": {"vectorize_sec": 4.0, "search_fit_sec": 3.6, "total_sec": 8.0}, "total": 36.7}
