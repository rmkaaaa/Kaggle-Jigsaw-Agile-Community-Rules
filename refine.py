"""Grouped folds exclude matching examples. Blending word and character models reached 0.8148.
На групповых фолдах без совпадающих примеров ансамбль дал 0,8148.
"""
from train import (load_comments, EXAMPLES, LABEL, word_features, character_features,
                   LogisticRegression, roc_auc_score, export_predictions, pd, np)
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from scipy.special import expit


def normalize(text):
    return text.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()


def support(pool, queries):
    rows = []
    for col in EXAMPLES:
        rows.append(pd.DataFrame({"text":pool[col], "label":int(col.startswith("positive"))}))
    df = pd.concat(rows, ignore_index=True)
    df["key"] = normalize(df.text)
    df = df[~df.key.isin(normalize(queries.body))]
    unambiguous = df.groupby("key").label.transform("nunique").eq(1)
    return df[unambiguous].drop_duplicates("key")


def models(pool, queries):
    data = support(pool, queries)
    if data.label.nunique() < 2:
        raise ValueError("Need both positive and negative rule examples")
    result = {}
    for label, vectorizer in [("word",word_features()), ("char",character_features())]:
        x = vectorizer.fit_transform(data.text)
        z = vectorizer.transform(queries.body)
        for scale in [.5, 4, 20]:
            clf = LogisticRegression(C=scale, class_weight="balanced", max_iter=500)
            result[f"{label}_{scale}"] = clf.fit(x,data.label).predict_proba(z)[:,1]
        svm = LinearSVC(C=1, dual=True, random_state=42)
        result[label+"_svm"] = expit(svm.fit(x,data.label).decision_function(z))
    result["blend"] = np.mean(list(result.values()), axis=0)
    return pd.DataFrame(result, index=queries.index)


def validate(train):
    scores = {}
    for rule, frame in train.groupby("rule"):
        folds = GroupKFold(n_splits=5).split(frame, groups=normalize(frame.body))
        preds = pd.concat([models(frame.iloc[a], frame.iloc[b]) for a,b in folds])
        scores[rule.split(":")[0]] = preds.loc[frame.index].apply(
            lambda p: roc_auc_score(frame[LABEL], p))
    table = pd.DataFrame(scores)
    table["mean_auc"] = table.mean(axis=1)
    return table


def infer(train, test, best):
    predictions = []
    for rule, queries in test.groupby("rule"):
        pool = pd.concat([train.loc[train.rule==rule, EXAMPLES], queries[EXAMPLES]])
        predictions.append(models(pool, queries)[best])
    return pd.concat(predictions).loc[test.index].values


if __name__ == "__main__":
    train, test, sample = load_comments()
    scores = validate(train)
    scores.to_csv("refined.csv")
    print(scores)
    export_predictions(sample, infer(train, test, scores.mean_auc.idxmax()))
