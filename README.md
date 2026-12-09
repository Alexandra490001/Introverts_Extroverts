![](UTA-DataScience-Logo.png)

# Introverts vs. Extroverts Classification

This project uses the XGBoost machine learning algorithm to predict whether an individual is an introvert or extrovert based on behavioral and social activity features from the Kaggle *Predict the Introverts from the Extroverts* competition.
(https://www.kaggle.com/competitions/playground-series-s5e7).

## Overview

The tuned XGBoost model achieved 96.90% accuracy on the validation set, compared with 73.95% for the majority-class baseline. This project uses the Kaggle Predict the Introverts from the Extroverts dataset to classify individuals as Introverts or Extroverts based on seven behavioral and social-activity features. The project involved exploring and cleaning the data, handling missing values, encoding categorical variables, and training an XGBoost classifier. Hyperparameter tuning with five-fold cross-validation produced a small improvement over the original XGBoost model, which achieved 96.84% accuracy. Finally, the selected model was retrained using all labeled training records to generate predictions for the competition test data.

## Summary of Work Done

### Data

The dataset comes from the [Kaggle Playground Series - Season 5, Episode 7](https://www.kaggle.com/competitions/playground-series-s5e7).

The training dataset contains **18,524 rows and 9 columns**: one identifier, seven predictor features, and one target variable. The test dataset contains **6,175 rows and 8 columns**.

The seven predictor features consist of:

- **Five numerical features:** `Time_spent_Alone`, `Social_event_attendance`, `Going_outside`, `Friends_circle_size`, and `Post_frequency`.
- **Two categorical features:** `Stage_fear` and `Drained_after_socializing`.

The target variable is `Personality`, with two classes:

| Personality | Records | Percentage |
|:------------|--------:|-----------:|
| Extrovert   | 13,699  | 73.95%     |
| Introvert   | 4,825   | 26.05%     |
| **Total**   | **18,524** | **100%** |

The data was divided into an 80% training set (14,819 records) and a 20% validation set (3,705 records). A stratified split with `random_state=2008` was used to preserve the class proportions. The separate Kaggle test dataset was reserved for final predictions.

### Preprocessing / Clean Up

The identifier column (`id`) was removed from the predictor features because it identifies each record rather than describing personality. The target column (`Personality`) was separated from the input features.

The training data contained missing values in both numerical and categorical features. Removing every row with a missing value would have eliminated **8,335 records**, approximately **45%** of the dataset. Instead, missing values were handled through imputation:

- Numerical features: missing values were replaced with the median.
- Categorical features: missing values were replaced with the most frequent category.

The imputers were fitted on the training split and then applied to the validation split. This preserved the validation data for evaluation.

The categorical features used Yes/No values, which were encoded as:

- No = 0
- Yes = 1

The target labels were encoded as:

- Extrovert = 0
- Introvert = 1

The notebook found no duplicate training rows. The numerical feature ranges were also examined, and no clearly impossible values were identified.

### Data Visualization

The notebook includes numerical distributions, normalized comparisons by personality class, categorical percentage tables and charts, and a correlation heatmap.

The numerical feature histograms compare Introverts and Extroverts using the same bin edges and `density=True`, allowing their distributions to be compared.

The comparisons showed these general patterns:

- Introverts generally had higher `Time_spent_Alone` values.
- Extroverts generally had higher `Social_event_attendance`, `Going_outside`, `Friends_circle_size`, and `Post_frequency` values.

The categorical percentage tables showed strong differences between the two personality groups.

**Stage_fear**

| Personality | No | Yes |
|:------------|---:|----:|
| Extrovert | 98.12% | 1.88% |
| Introvert | 7.23% | 92.77% |

**Drained_after_socializing**

| Personality | No | Yes |
|:------------|---:|----:|
| Extrovert | 98.22% | 1.78% |
| Introvert | 7.54% | 92.46% |

The correlation heatmap showed that `Time_spent_Alone` was negatively correlated with the other numerical features. Social activity features showed positive relationships with one another.

## Problem Formulation

This is a binary classification problem.

The model receives seven predictor features describing social habits and personality-related responses. It predicts one of two output labels: `Extrovert` or `Introvert`.

XGBoost was selected because it can model relationships among tabular features and provides feature-importance measurements. A `DummyClassifier` was used first as a simple baseline that always predicts the most frequent class.

## Training

### How the Model Was Trained

The baseline model used:

`DummyClassifier(strategy="most_frequent")`

The original XGBoost model used:

- `n_estimators=100`
- `max_depth=3`
- `learning_rate=0.1`
- `objective="binary:logistic"`
- `eval_metric="logloss"`
- `random_state=2008`

GridSearchCV was then used to tune the XGBoost model. The search tested **27 combinations** of:

- `n_estimators`: 100, 200, and 300
- `max_depth`: 2, 3, and 4
- `learning_rate`: 0.05, 0.1, and 0.2

Five-fold cross-validation was used with accuracy as the scoring metric.

The best parameters were:

| Parameter | Selected Value |
|:----------|---------------:|
| `learning_rate` | 0.2 |
| `max_depth` | 2 |
| `n_estimators` | 100 |

The best cross-validation accuracy was **96.88%**.

## Performance Results

Accuracy measures the proportion of validation predictions that were correct. Precision measures how often predictions for a class were correct, while recall measures how many actual members of a class were identified. The F1-score combines precision and recall.

The following results were obtained on the held-out validation dataset:

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 |
|:------|---------:|-------------------:|----------------:|------------:|
| Majority-class baseline | 73.95% | — | — | — |
| Original XGBoost | 96.84% | 96.84% | 96.84% | 96.84% |
| **Tuned XGBoost** | **96.90%** | **96.90%** | **96.90%** | **96.90%** |

The tuned model slightly improved on the original XGBoost model and performed substantially better than the majority-class baseline.

The tuned model's classification report showed approximately:

| Class | Precision | Recall | F1-score |
|:-----|----------:|-------:|---------:|
| Extrovert | 98% | 98% | 98% |
| Introvert | 94% | 94% | 94% |

These class-specific results are important because the dataset contains more Extroverts than Introverts.

### Feature Importance

The tuned XGBoost model identified `Drained_after_socializing` as its most important feature.

| Feature | Importance |
|:--------|-----------:|
| `Drained_after_socializing` | 0.830210 |
| `Stage_fear` | 0.069825 |
| `Time_spent_Alone` | 0.068525 |
| `Social_event_attendance` | 0.015556 |
| `Going_outside` | 0.009698 |
| `Post_frequency` | 0.005014 |
| `Friends_circle_size` | 0.001172 |

This indicates that the model relied most heavily on whether someone reported feeling drained after socializing. Feature importance describes the model's use of features; it does not establish that a feature causes a personality type.

## Final Model and Submission

After validation and hyperparameter tuning, the selected XGBoost model was trained again using all **18,524 labeled training records**.

New imputers were fitted on the full training data and applied to the **6,175 test records**. The final model generated predictions for the test dataset and saved them in `submission.csv`.

The notebook checked that:

- The submission contained 6,175 rows.
- The columns matched the sample submission: `id` and `Personality`.
- There were no missing values in the submission.

The notebook verifies the submission file format, but does not report a Kaggle leaderboard score.

## Conclusion and Future Work

The tuned XGBoost model achieved **96.90% validation accuracy**, outperforming the majority-class baseline and the original XGBoost model. The results suggest that the available social-habit and personality-related features contain useful information for distinguishing between the two classes.

The most important feature was `Drained_after_socializing`, followed by `Stage_fear` and `Time_spent_Alone`.

Future work could include placing preprocessing inside a machine learning pipeline during cross-validation, testing additional models, and evaluating a Kaggle submission using the competition's official metric.

## How to Reproduce the Results

### 1. Obtain the Data

Download the competition data from the [Kaggle competition page](https://www.kaggle.com/competitions/playground-series-s5e7).

Place these files in the project directory:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

The data files should not be committed to the public GitHub repository.

### 2. Install the Required Packages

```bash
pip install pandas numpy matplotlib scikit-learn xgboost jupyter


