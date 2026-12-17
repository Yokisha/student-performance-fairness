# Student performance: early prediction and group reliability

Can we identify students at risk of failing before any grades exist, and does the model catch failing students equally well in different groups?

## Research question

Using only background information, how well can a model identify students who will fail Portuguese, and does the share of failing students it catches differ by sex, school or address type?

- **Target:** a student is at risk when the final grade G3 is below 10 out of 20.
- **Main model:** uses no grades and no absences, because neither is known at the start of the year.
- **Main group measure:** failure recall, the share of students who really failed that the model caught. A missed student gets no help, so this is treated as the more serious error.

## Main findings

1. Background information helps, but only moderately. The chosen random forest reached a macro F1 of 0.71 in cross-validation and 0.70 on the test set, where it caught 16 of 25 failing students and raised 21 false alarms.
2. Earlier grades make the task much easier. Macro F1 rose from 0.71 to 0.80 with absences and G1, and to 0.85 with G2 as well.
3. In cross-validation the model caught a smaller share of failing students at school GP (0.52) than at MS (0.80). At MS it also wrongly flagged 36% of passing students, against 7% at GP. The GP figure rests on only 25 failing students, fewer than the 30 this project requires, and the test set is too small to confirm the recall gap. Treat it as a warning sign, not a conclusion.
4. There is no consistent evidence of a recall gap by sex or address. Both gaps change direction between cross-validation and the test set. This does not show that the model is fair.

## Data

The project uses the Portuguese-language course file from the UCI Student Performance dataset, licensed under CC BY 4.0. It is downloaded from UCI, checked against a SHA-256 hash and never modified.

- 649 students, 33 columns, 0 missing values, 0 duplicate rows
- 100 students failed (15.4%), so the classes are imbalanced
- 15 students have a final grade of 0. The dataset does not say why, and they are kept as failures
- The failure rate is 7.6% at school GP and 30.1% at school MS

![Final grade distribution](results/grade_distribution.png)

## Method

- **Split:** 25% of students are held out as a stratified test set, with seed 42.
- **Features:** the main model uses 29 background columns. Other feature sets are compared to show the effect of removing group columns and of adding absences, G1 and G2.
- **Models:** two dummy models, logistic regression, random forest and gradient boosting. Trained models use balanced class weights. Settings were fixed in advance, not tuned.
- **Preprocessing:** scaling and one-hot encoding sit inside a scikit-learn pipeline, so they are fitted only on the training part of each fold.
- **Selection:** the model with the highest mean macro F1 in 5-fold stratified cross-validation, repeated 10 times on the training set.
- **Group check:** recall with 95% Wilson intervals, and gaps with Newcombe intervals. Groups with fewer than 30 failing students are marked as too small.

### Why G1 and G2 need care

G1 and G2 are earlier grades in the same course, and their correlations with G3 are 0.83 and 0.92. A model that uses them can score well while being too late to help early. They are leakage for a prediction made at the start of the year, but valid inputs for one made after those grades are known.

## Results

### Cross-validation with background information

Mean ± standard deviation over all folds.

| Model | Macro F1 | Balanced accuracy | Failure recall | Accuracy |
|---|---|---|---|---|
| always pass | 0.458 ± 0.000 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.846 ± 0.001 |
| random by class share | 0.511 ± 0.049 | 0.511 ± 0.046 | 0.152 ± 0.079 | 0.759 ± 0.024 |
| logistic regression | 0.647 ± 0.046 | 0.707 ± 0.061 | 0.627 ± 0.131 | 0.762 ± 0.040 |
| random forest | 0.713 ± 0.056 | 0.766 ± 0.068 | 0.689 ± 0.132 | 0.818 ± 0.041 |
| gradient boosting | 0.704 ± 0.049 | 0.751 ± 0.062 | 0.657 ± 0.132 | 0.815 ± 0.037 |

### Effect of the information used

Scores for the random forest.

| Information used | Macro F1 | Failure recall |
|---|---|---|
| Background only (main model) | 0.713 ± 0.056 | 0.689 ± 0.132 |
| Background without sex, school, address | 0.686 ± 0.049 | 0.601 ± 0.130 |
| Background + absences | 0.709 ± 0.057 | 0.669 ± 0.132 |
| Background + absences + G1 | 0.805 ± 0.037 | 0.859 ± 0.092 |
| Background + absences + G1 + G2 | 0.848 ± 0.040 | 0.952 ± 0.050 |

![Model scores](results/model_scores.png)

### Test set

| Model | Macro F1 | Balanced accuracy | Failure recall | Accuracy | Caught | Missed | False alarms |
|---|---|---|---|---|---|---|---|
| always pass | 0.458 | 0.500 | 0.000 | 0.847 | 0 | 25 | 0 |
| random forest | 0.701 | 0.744 | 0.640 | 0.816 | 16 | 9 | 21 |

Always predicting a pass gives 84.7% accuracy, higher than the model's 81.6%, but catches nobody. This is why accuracy is not used alone.

### Permutation importance

![Permutation importance](results/permutation_importance.png)

Shuffling `failures`, the number of past class failures, lowered macro F1 most, by 0.098 on average. Most other features have a small drop compared with its variation between folds. Importance describes what this model relies on. It does not show what causes students to fail, and related features can share or hide each other's importance.

### Group check

![Failure recall by group](results/group_recall.png)

| Sample | Attribute | Group | Students | Failed | Caught | Failure recall (95% interval) | False alarm rate | Too small |
|---|---|---|---|---|---|---|---|---|
| cross-validation | sex | F | 282 | 38 | 28 | 0.74 (0.58 to 0.85) | 0.11 | no |
| cross-validation | sex | M | 204 | 37 | 25 | 0.68 (0.51 to 0.80) | 0.21 | no |
| cross-validation | school | GP | 318 | 25 | 13 | 0.52 (0.33 to 0.70) | 0.07 | yes |
| cross-validation | school | MS | 168 | 50 | 40 | 0.80 (0.67 to 0.89) | 0.36 | no |
| cross-validation | address | R | 149 | 32 | 25 | 0.78 (0.61 to 0.89) | 0.27 | no |
| cross-validation | address | U | 337 | 43 | 28 | 0.65 (0.50 to 0.78) | 0.11 | no |
| test | sex | F | 101 | 12 | 7 | 0.58 (0.32 to 0.81) | 0.13 | yes |
| test | sex | M | 62 | 13 | 9 | 0.69 (0.42 to 0.87) | 0.18 | yes |
| test | school | GP | 105 | 7 | 4 | 0.57 (0.25 to 0.84) | 0.06 | yes |
| test | school | MS | 58 | 18 | 12 | 0.67 (0.44 to 0.84) | 0.38 | yes |
| test | address | R | 48 | 12 | 6 | 0.50 (0.25 to 0.75) | 0.33 | yes |
| test | address | U | 115 | 13 | 10 | 0.77 (0.50 to 0.92) | 0.09 | yes |

| Sample | Attribute | Comparison | Recall gap (95% interval) |
|---|---|---|---|
| cross-validation | sex | F minus M | +0.06 (-0.14 to +0.26) |
| cross-validation | school | GP minus MS | -0.28 (-0.48 to -0.06) |
| cross-validation | address | R minus U | +0.13 (-0.08 to +0.31) |
| test | sex | F minus M | -0.11 (-0.43 to +0.24) |
| test | school | GP minus MS | -0.10 (-0.46 to +0.26) |
| test | address | R minus U | -0.27 (-0.56 to +0.10) |

In the test set, 6 of 6 groups are marked as too small, so those rows should not be used for conclusions. The school difference has a possible explanation: failure is more common at MS and school is an input, so the model may flag MS students more readily. This was not tested separately.

## Limitations

- Background answers such as study time and alcohol use come from a questionnaire. The project assumes they would be the same at the start of the year, which the data cannot confirm.
- The data covers two Portuguese schools and one course, and was published in 2008. The results may not apply elsewhere.
- With 25 failing students in the test set, one student changes failure recall by several points.
- Scores from repeated folds share training data, so their standard deviation is not a confidence interval.
- The group intervals treat predictions as independent, which is only approximate for cross-validation. Several comparisons were made without correction.
- The groups (sex, school, address) overlap and are compared one at a time.
- Equal recall is only one definition of fairness.
- This is a study project and should not be used to make decisions about real students.

## How to run it

Developed with Python 3.11.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.run_all
python -m pytest
```

The first command that needs the data downloads it. `src.run_all` recreates every file in `results/` and writes this README from `README.template.md`, so the reported results come from saved output files.

| Path | Content |
|---|---|
| `src/` | data loading, features, models, evaluation, group check, figures, report |
| `tests/` | tests for data loading, leakage, group measures and the report |
| `notebooks/` | a walk through the data and the results |
| `results/` | saved tables and figures |

## Credits

- **Idea:** predicting school performance from student background and earlier grades, from Cortez and Silva (2008).
- **Data:** the UCI Student Performance dataset by Paulo Cortez, used unchanged under CC BY 4.0.
- **Code:** completely new. It was written from scratch for this project's own question about reliability across student groups, and no code was copied from other projects.

## References

- Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
- Cortez, P. and Silva, A. (2008). Using data mining to predict secondary school student performance. Proceedings of the 5th Future Business Technology Conference.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association, 22(158), 209-212.
- Newcombe, R. G. (1998). Interval estimation for the difference between independent proportions: comparison of eleven methods. Statistics in Medicine, 17(8), 873-890.

Main libraries: pandas, NumPy, scikit-learn, matplotlib and pytest.
