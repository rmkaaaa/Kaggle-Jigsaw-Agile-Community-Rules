import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data")
SEED = 42


def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def unique(ids):
    if ids.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected unique nonempty keys")


def finite(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite result")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

LABEL = "rule_violation"
EXAMPLES = ["positive_example_1", "positive_example_2", "negative_example_1", "negative_example_2"]


def load_comments():
    train, test, sample = map(read, ["train", "test", "sample_submission"])
    unique(train.row_id)
    unique(test.row_id)
    if not test.row_id.equals(sample.row_id):
        raise ValueError("Unexpected test order")
    return train, test, sample


def word_features():
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)


def character_features():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)


def fit_text_classifier(vectorizer, train, valid):
    x = vectorizer.fit_transform(train.body)
    model = LogisticRegression(C=3, max_iter=400)
    model.fit(x, train[LABEL])
    return model.predict_proba(vectorizer.transform(valid.body))[:, 1]


def example_similarity(vectorizer, frame, column):
    a = vectorizer.transform(frame.body)
    b = vectorizer.transform(frame[column])
    return np.asarray(a.multiply(b).sum(axis=1)).ravel()


def rule_margin(vectorizer, frame):
    a, b, c, d = [example_similarity(vectorizer, frame, col) for col in EXAMPLES]
    return np.maximum(a, b) - np.maximum(c, d)


def calibrate_margin(train, valid):
    vectorizer = word_features().fit(train.body)
    x = rule_margin(vectorizer, train)
    model = LogisticRegression(C=100).fit(x[:, None], train[LABEL])
    return model.predict_proba(rule_margin(vectorizer, valid)[:, None])[:, 1]


def compare_models(train, valid):
    words = fit_text_classifier(word_features(), train, valid)
    chars = fit_text_classifier(character_features(), train, valid)
    margin = calibrate_margin(train, valid)
    return dict(words=words, chars=chars, margin=margin,
                blend=0.25 * (words + chars) + 0.5 * margin)


def hold_out_each_rule(train):
    rows = []
    for a, b in LeaveOneGroupOut().split(train, groups=train.rule):
        valid = train.iloc[b]
        preds = compare_models(train.iloc[a], valid)
        rows.append({k: roc_auc_score(valid[LABEL], v) for k, v in preds.items()})
    return pd.DataFrame(rows).T


def summarize_folds(folds):
    folds.columns = ["rule_" + str(i) for i in range(len(folds.columns))]
    folds["mean_auc"] = folds.mean(axis=1)
    finite(folds.values)
    return folds


def export_predictions(sample, p):
    finite(p)
    sample[LABEL] = p
    sample.to_csv("submission.csv", index=False)


def main():
    train, test, sample = load_comments()
    scores = summarize_folds(hold_out_each_rule(train))
    scores.to_csv("scores.csv")
    best = scores.mean_auc.idxmax()
    export_predictions(sample, compare_models(train, test)[best])


if __name__ == "__main__":
    main()
