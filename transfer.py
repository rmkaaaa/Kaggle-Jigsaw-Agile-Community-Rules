"""Intent cues improved macro AUC from 0.6132 to 0.6792. Generic style features hurt.
Признаки намерения подняли AUC с 0,6132 до 0,6792. Стиль ухудшил результат.
"""
import re
from train import load_comments, compare_models, np, pd, LABEL, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def cues(frame):
    text = frame.body.str.lower()
    patterns = [r"https?://|www\.", r"\?", r"!", r"\d", r"\b(?:you|your)\b",
                r"\b(?:should|must|need|can|could|would|please)\b",
                r"\b(?:i|me|my)\b", r"\b(?:check|click|visit|join|try)\b",
                r"\b(?:what|how|why|when|where)\b", r"\b(?:if|then)\b"]
    return np.log1p(np.column_stack([text.str.len(), *[text.str.count(p) for p in patterns]]))


def compare(train, valid):
    base = compare_models(train,valid)["blend"]
    result = {"previous":base}
    for strength in [.01,.1,1]:
        model = make_pipeline(StandardScaler(),LogisticRegression(C=strength))
        prob = model.fit(cues(train),train[LABEL]).predict_proba(cues(valid))[:,1]
        for weight in [.25,.5,1]:
            result[f"style_{strength}_{weight}"] = base*(1-weight)+weight*prob
    # Match the stated rule to intent cues / Признаки намерения по тексту правила
    ad = r"https?://|www\.|\b(?:discount|promo|subscribe|stream|channel|shop|check out|sale|buy|click|sign up|join us|referral|coupon|free trial|order now|follow me|my video|my site|my blog)\b"
    law = r"\b(?:lawyer|attorney|sue|lawsuit|court|legally|illegal|legal|police|charges|rights|custody|landlord|tenant|liability|liable|contract|lease|evict|evidence|prosecutor|judge|file a report|restraining order)\b"
    body = valid.body.str.lower()
    intent = body.str.contains(r"\b(?:should|need to|must|can i|you can|you could|i would|recommend|make sure|please|advice|help)\b")
    direct = np.where(valid.rule.str.contains("Advertising"),
                      body.str.contains(ad).astype(float),
                      np.where(valid.rule.str.contains("legal advice"), body.str.contains(law).astype(float)+.4*intent, 0.0))
    for weight in [.05,.15,.35]:
        result[f"intent_{weight}"] = (base + weight*direct)/(1+1.4*weight)
    return result


if __name__ == "__main__":
    train, test, sample = load_comments()
    rows = {}
    for a,b in LeaveOneGroupOut().split(train,groups=train.rule):
        valid = train.iloc[b]
        rows[valid.rule.iloc[0].split(":")[0]] = {
            key:roc_auc_score(valid[LABEL],p)
            for key,p in compare(train.iloc[a],valid).items()}
    scores = pd.DataFrame(rows)
    scores["mean_auc"] = scores.mean(axis=1)
    print(scores)
    scores.to_csv("transfer.csv")
