# Moderation under a new rule

[Competition data](https://www.kaggle.com/competitions/jigsaw-agile-community-rules/data)

Train on one rule and score on the other, then reverse. The columns in scores.csv follow alphabetical rule order. Only two rules are labeled, so estimates of transfer to new rules are uncertain.

The margin measures how much closer each comment is to its nearest violation example than its nearest allowed example. The vocabulary is learned on training comments only.

The blend gives half the weight to the example margin and a quarter each to word and character classifiers. Selection uses mean per-rule ROC AUC.

The supplied test has ten example rows. Predictions verify the output format only.

The blend scored 0.6132 macro AUC. The gap between rules is larger than the gain over character features.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
