# Moderation under a new rule

[Competition data](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/data)

Train on one rule and score on the other, then reverse. The columns in scores.csv follow alphabetical rule order. Only two rules are labeled, so estimates of transfer to new rules are uncertain.

The margin measures how much closer each comment is to its nearest violation example than its nearest allowed example. The vocabulary is learned on training comments only.

The blend gives half the weight to the example margin and a quarter each to word and character classifiers. Selection uses mean per-rule ROC AUC.

The supplied test has ten example rows. Predictions verify the output format only.

Rule-specific cues raised mean AUC from 0.6132 to **0.6792** on the same two held-out rules. The tuned cues target these rules only. A separate five-fold experiment using pooled examples within each rule reached **0.8148**. Its validation protocol differs.

## Reproduce

Place the inputs listed in inputs.sha256 under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python transfer.py
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python refine.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
