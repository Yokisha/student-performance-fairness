# Student performance: early prediction and group reliability

Can we identify students at risk of failing before any grades exist, and does the model catch failing students equally well in different groups?

## Research question

Using only background information, how well can a model identify students who will fail Portuguese, and does the share of failing students it catches differ by sex, school or address type?

- **Target:** a student is at risk when the final grade G3 is below $pass_mark out of 20.
- **Main model:** uses no grades and no absences, because neither is known at the start of the year.
- **Main group measure:** failure recall, the share of students who really failed that the model caught. A missed student gets no help, so this is treated as the more serious error.

## Main findings

1. Background information helps, but only moderately. The chosen $model reached a macro F1 of $f1_background in cross-validation and $test_f1 on the test set, where it caught $test_caught of $test_failed failing students and raised $test_false_alarms false alarms.
2. Earlier grades make the task much easier. Macro F1 rose from $f1_background to $f1_g1 with absences and G1, and to $f1_g2 with G2 as well.
3. In cross-validation the model caught a smaller share of failing students at school GP ($gp_recall) than at MS ($ms_recall). At MS it also wrongly flagged $ms_alarms of passing students, against $gp_alarms at GP. The GP figure rests on only $gp_failed failing students, fewer than the $min_failures this project requires, and the test set is too small to confirm the recall gap. Treat it as a warning sign, not a conclusion.
4. There is no consistent evidence of a recall gap by sex or address. Both gaps change direction between cross-validation and the test set. This does not show that the model is fair.

## Data

The project uses the Portuguese-language course file from the UCI Student Performance dataset, licensed under CC BY 4.0. It is downloaded from UCI, checked against a SHA-256 hash and never modified.

- $students students, $columns columns, $missing missing values, $duplicates duplicate rows
- $failed students failed ($failure_share), so the classes are imbalanced
- $zeros students have a final grade of 0. The dataset does not say why, and they are kept as failures
- The failure rate is $gp_rate at school GP and $ms_rate at school MS

![Final grade distribution](results/grade_distribution.png)

## Method

- **Split:** $test_share of students are held out as a stratified test set, with seed $seed.
- **Features:** the main model uses $background_count background columns. Other feature sets are compared to show the effect of removing group columns and of adding absences, G1 and G2.
- **Models:** two dummy models, logistic regression, random forest and gradient boosting. Trained models use balanced class weights. Settings were fixed in advance, not tuned.
- **Preprocessing:** scaling and one-hot encoding sit inside a scikit-learn pipeline, so they are fitted only on the training part of each fold.
- **Selection:** the model with the highest mean macro F1 in $folds-fold stratified cross-validation, repeated $repeats times on the training set.
- **Group check:** recall with 95% Wilson intervals, and gaps with Newcombe intervals. Groups with fewer than $min_failures failing students are marked as too small.

### Why G1 and G2 need care

G1 and G2 are earlier grades in the same course, and their correlations with G3 are $corr_g1 and $corr_g2. A model that uses them can score well while being too late to help early. They are leakage for a prediction made at the start of the year, but valid inputs for one made after those grades are known.

## Results

### Cross-validation with background information

Mean ± standard deviation over all folds.

$model_table

### Effect of the information used

Scores for the $model.

$feature_set_table

![Model scores](results/model_scores.png)

### Test set

$test_table

Always predicting a pass gives $dummy_accuracy accuracy, higher than the model's $model_accuracy, but catches nobody. This is why accuracy is not used alone.

### Permutation importance

![Permutation importance](results/permutation_importance.png)

Shuffling `$top_feature`, the number of past class failures, lowered macro F1 most, by $top_drop on average. Most other features have a small drop compared with its variation between folds. Importance describes what this model relies on. It does not show what causes students to fail, and related features can share or hide each other's importance.

### Group check

![Failure recall by group](results/group_recall.png)

$group_table

$gap_table

In the test set, $small_groups of $all_groups groups are marked as too small, so those rows should not be used for conclusions. The school difference has a possible explanation: failure is more common at MS and school is an input, so the model may flag MS students more readily. This was not tested separately.

## Limitations

- Background answers such as study time and alcohol use come from a questionnaire. The project assumes they would be the same at the start of the year, which the data cannot confirm.
- The data covers two Portuguese schools and one course, and was published in 2008. The results may not apply elsewhere.
- With $test_failed failing students in the test set, one student changes failure recall by several points.
- Scores from repeated folds share training data, so their standard deviation is not a confidence interval.
- The group intervals treat predictions as independent, which is only approximate for cross-validation. Several comparisons were made without correction.
- The groups ($group_names) overlap and are compared one at a time.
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
