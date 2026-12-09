![](UTA-DataScience-Logo.png)

# Introverts vs. Extroverts Classification

This project uses the XGBoost machine learning algorithm to predict whether an individual is an introvert or extrovert based on behavioral and social activity features from the Kaggle *Predict the Introverts from the Extroverts* competition.
(https://www.kaggle.com/competitions/playground-series-s5e7).

## Overview

The tuned XGBoost model achieved 96.90% accuracy on the validation set, compared with 73.95% for the majority-class baseline. This project uses the Kaggle Predict the Introverts from the Extroverts dataset to classify individuals as Introverts or Extroverts based on seven behavioral and social-activity features. The project involved exploring and cleaning the data, handling missing values, encoding categorical variables, and training an XGBoost classifier. Hyperparameter tuning with five-fold cross-validation produced a small improvement over the original XGBoost model, which achieved 96.84% accuracy. Finally, the selected model was retrained using all labeled training records to generate predictions for the competition test data.

## Summary of Work Done

### Data

The dataset comes from the [Kaggle Playground Series - Season 5, Episode 7](https://www.kaggle.com/competitions/playground-series-s5e7).

The training dataset contains **18,524 rows and 9 columns**: one ID column, seven predictor features, and one target variable. The test dataset contains **6,175 rows and 8 columns**: one ID column and the same seven predictor features, without the target variable.

The seven predictor features consist of:

- **Five numerical features:** `Time_spent_Alone`, `Social_event_attendance`, `Going_outside`, `Friends_circle_size`, and `Post_frequency`.
- **Two categorical features:** `Stage_fear` and `Drained_after_socializing`.

The target variable is `Personality`, with two classes: `Extrovert` and `Introvert`.

The class distribution in the original training dataset is:

| Personality Class | Number of Records | Percentage |
|---|---:|---:|
| Extrovert | 13,699 | 73.95% |
| Introvert | 4,825 | 26.05% |
| **Total** | **18,524** | **100%** |

The data was divided into an 80% training set (14,819 records) and a 20% validation set (3,705 records). A stratified split with `random_state=2008` was used to preserve the class proportions. The separate Kaggle test dataset was reserved for final predictions.

### Preprocessing / Clean Up

The dataset was inspected for missing values, duplicate records, data types, and unusual numerical values before model training.

The `id` column was removed from the model inputs because it identifies individual records rather than describing behavioral characteristics. No duplicate rows were found during the data inspection.

The dataset contained missing values in the predictor features. Removing every row containing at least one missing value would have eliminated approximately 8,335 records, or about 45% of the training dataset. To retain these observations, missing values were handled through imputation.

Numerical features were imputed using the median, while categorical features were imputed using the most frequent value (mode). The median was selected because it is less affected by unusually high or low values than the mean.

The two categorical features, `Stage_fear` and `Drained_after_socializing`, contained Yes/No values. These were encoded numerically using `No = 0` and `Yes = 1`. The target variable was also encoded, with `Extrovert = 0` and `Introvert = 1`.

The numerical features were inspected for unusual values and potential outliers. Some high values were observed in `Time_spent_Alone`, but these observations were not removed from the dataset.

For validation, the imputers were fitted using the training subset and then applied to the validation subset. For the final competition predictions, new imputers were fitted using all 18,524 labeled training records and applied to the competition test data.

No additional features were created, and no records were removed because of outliers or duplicate rows.

The complete preprocessing code and data-cleaning decisions are available in `Introverts_Extroverts.ipynb`.

### Data Visualization

Exploratory data analysis was used to understand how the numerical and categorical features differed between Introverts and Extroverts before model training.

For numerical features, density-normalized histograms were used to compare the distributions of the two personality classes. Shared bin edges and `density=True` were used so that the distributions could be compared fairly without the larger Extrovert class dominating the plots because of its higher number of observations.

The numerical distributions show that Introverts generally have higher `Time_spent_Alone` values. In comparison, Extroverts generally have higher values for `Social_event_attendance`, `Going_outside`, `Friends_circle_size`, and `Post_frequency`.

<img width="400" height="400" alt="download" src="https://github.com/user-attachments/assets/e23afa70-b9b2-4367-9be4-8f199c777f67" />

The categorical features were compared using percentages within each personality class instead of raw counts. This makes the differences between the two classes easier to interpret.

The percentages for `Stage_fear` were:

| Personality | No | Yes |
|---|---:|---:|
| Extrovert | 98.12% | 1.88% |
| Introvert | 7.23% | 92.77% |

The percentages for `Drained_after_socializing` were:

| Personality | No | Yes |
|---|---:|---:|
| Extrovert | 98.22% | 1.78% |
| Introvert | 7.54% | 92.46% |

These comparisons show that Introverts in this dataset more frequently reported stage fear and feeling drained after socializing. Extroverts more frequently reported not experiencing these characteristics.

<img width="600" height="300" alt="download" src="https://github.com/user-attachments/assets/5ee128b2-93de-4d82-bdbc-9f1cb3a6672f" />

The numerical features were also examined using correlation analysis. `Time_spent_Alone` was negatively correlated with the other numerical social-activity features, while several social-activity features were positively related.

These visualizations helped identify differences in the dataset and provided useful context for the classification task. They describe patterns in the data and do not establish causal relationships.

## Problem Formulation

This project addresses a binary classification problem. The objective is to predict the `Personality` target variable using seven behavioral and social-activity features.

The model receives the following input features:

- `Time_spent_Alone`
- `Stage_fear`
- `Social_event_attendance`
- `Going_outside`
- `Drained_after_socializing`
- `Friends_circle_size`
- `Post_frequency`

The output is one of two classes:

- `Extrovert`
- `Introvert`

The primary model used was **XGBoost (Extreme Gradient Boosting)**. XGBoost was selected because it is a tree-based boosting algorithm suitable for structured tabular data and can model relationships between multiple predictor features.

A `DummyClassifier` using `strategy="most_frequent"` was also used as a baseline. This classifier always predicts the majority class, Extrovert, and provides a simple reference for evaluating whether the trained model improves on a basic prediction strategy.

Two XGBoost configurations were evaluated.

The original XGBoost model used:

| Parameter | Value |
|---|---:|
| `n_estimators` | 100 |
| `max_depth` | 3 |
| `learning_rate` | 0.1 |

The second configuration used GridSearchCV to tune the model. The search evaluated 27 combinations using five-fold cross-validation.

The following parameter values were tested:

| Parameter | Values Tested |
|---|---|
| `n_estimators` | 100, 200, 300 |
| `max_depth` | 2, 3, 4 |
| `learning_rate` | 0.05, 0.1, 0.2 |

The best configuration selected by GridSearchCV was:

| Parameter | Selected Value |
|---|---:|
| `n_estimators` | 100 |
| `max_depth` | 2 |
| `learning_rate` | 0.2 |
| `objective` | `binary:logistic` |
| `eval_metric` | `logloss` |
| `random_state` | 2008 |

The selected configuration achieved approximately 96.88% cross-validation accuracy.

## Training

The main training challenge was preparing the dataset without losing a large portion of the available observations. Since approximately 45% of the training records contained at least one missing value, dropping incomplete rows would have significantly reduced the dataset. Median and mode imputation allowed the project to retain the records while preparing the features for model training.

Another challenge was selecting appropriate XGBoost settings. The original model already achieved high validation accuracy, so GridSearchCV was used to evaluate different combinations of tree depth, learning rate, and number of estimators. The tuned configuration produced a small improvement over the original model.

The unequal class distribution was also considered during evaluation. Since Extroverts represented approximately 73.95% of the training data, a model could achieve relatively high accuracy by favoring the majority class. The majority-class baseline and class-specific evaluation metrics were therefore included to provide a more meaningful comparison.

XGBoost is a gradient-boosting algorithm rather than a neural network, so the project does not use a traditional neural-network training curve. The notebook contains the model-training and validation procedures, including the selected hyperparameters and evaluation results.

One possible improvement to the training process would be to place preprocessing and model fitting together in a Scikit-learn pipeline. This would allow imputation to be fitted separately within each cross-validation fold, providing stricter separation during hyperparameter tuning.


## Performance comparison

The Kaggle competition uses **accuracy** as its evaluation metric. Accuracy measures the percentage of predictions that are correct.

$$
\text{Accuracy} =
\frac{\text{Number of Correct Predictions}}
{\text{Total Number of Predictions}}
$$

Because the target classes are imbalanced, precision, recall, and F1-score were also examined to understand how well the model identifies each personality class.

Precision measures how many predictions for a particular class are correct.

$$
\text{Precision} = \frac{TP}{TP+FP}
$$

Recall measures how many actual observations belonging to a class were correctly identified.

$$
\text{Recall} = \frac{TP}{TP+FN}
$$

The F1-score combines precision and recall into a single measure.

$$
F1 = 2 \times
\frac{\text{Precision} \times \text{Recall}}
{\text{Precision}+\text{Recall}}
$$

All models were evaluated using the same validation dataset containing 3,705 records.

### Overall model comparison

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-score |
|---|---:|---:|---:|---:|
| Majority-class baseline | 73.95% | — | — | — |
| Original XGBoost | 96.8421% | 96.8411% | 96.8421% | 96.8416% |
| Tuned XGBoost | **96.8961%** | **96.8951%** | **96.8961%** | **96.8956%** |

<img width="600" height="300" alt="download" src="https://github.com/user-attachments/assets/da8ed6c2-f1ad-4953-b4b0-de273db39d72" />

The tuned XGBoost model achieved the highest validation accuracy at approximately 96.90%. This was an improvement of approximately 22.95 percentage points over the majority-class baseline and approximately 0.05 percentage points over the original XGBoost model.

The five-fold cross-validation accuracy for the selected configuration was approximately 96.88%.

### Class-specific performance

Because the dataset contains more Extroverts than Introverts, the model's performance on each class is important.

The tuned XGBoost model achieved the following class-specific results:

| Personality Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Extrovert | 97.88% | 97.92% | 97.90% |
| Introvert | 94.09% | 93.99% | 94.04% |

The model performed well on both classes. The Extrovert class had slightly higher precision, recall, and F1-score, but the model also identified Introverts with approximately 94% precision and recall.

### Confusion matrix

The confusion matrix provides a breakdown of correct and incorrect predictions for the tuned model. Rows represent the actual classes, and columns represent the predicted classes.

| Actual / Predicted | Extrovert | Introvert |
|---|---:|---:|
| Extrovert | 2,683 | 57 |
| Introvert | 58 | 907 |

<img width="400" height="250" alt="download" src="https://github.com/user-attachments/assets/d79e8ff2-474b-4551-a4ad-fe1bde3d19e3" />

The model correctly classified 2,683 Extroverts and 907 Introverts. It incorrectly classified 57 Extroverts as Introverts and 58 Introverts as Extroverts.

The confusion matrix shows that the model made relatively few incorrect predictions across both classes.

### Feature importance

Feature importance was examined to understand which features contributed most to the tuned XGBoost model's predictions.

| Feature | Importance |
|---|---:|
| `Drained_after_socializing` | 0.650619 |
| `Stage_fear` | 0.099588 |
| `Time_spent_Alone` | 0.191756 |
| `Social_event_attendance` | 0.034514 |
| `Going_outside` | 0.010446 |
| `Post_frequency` | 0.009878 |
| `Friends_circle_size` | 0.003199 |

<img width="600" height="300" alt="download" src="https://github.com/user-attachments/assets/b5478338-7c7a-4dcd-9af8-d42b800388b8" />


`Drained_after_socializing` had the highest feature-importance value, followed by `Stage_fear` and `Time_spent_Alone`. This indicates that these features were particularly influential in the fitted model.

The high validation accuracy may partly reflect the strong differences between the two classes in the dataset, especially in the categorical features. The feature-importance results are consistent with the patterns observed during exploratory data analysis. However, high performance on this dataset does not establish that the model will generalize equally well to other populations or datasets. Feature importance also does not establish causation.

### Kaggle leaderboard comparison

The notebook generated a `submission.csv` file containing predictions for the 6,175 records in the competition test dataset.

A verified Kaggle leaderboard score is not available in the recorded project results. Therefore, this README reports the held-out validation results and baseline comparison rather than claiming a competition leaderboard score.

## Conclusions and future work

The project successfully developed an XGBoost classification model for predicting the Introvert and Extrovert labels in the Kaggle dataset.

The tuned model achieved 96.90% validation accuracy, substantially outperforming the majority-class baseline of 73.95%. It also achieved strong class-specific results, with F1-scores of 97.90% for Extroverts and 94.04% for Introverts.

The exploratory analysis showed differences between the two classes in their behavioral and social-activity features. The feature-importance analysis identified `Drained_after_socializing` as the most influential feature used by the fitted model.

The results suggest that the dataset contains strong patterns that can help distinguish between the two target classes. However, the model should not be treated as a definitive assessment of an individual's personality. Its predictions reflect patterns in this particular dataset and may not apply to every individual.

There are several opportunities to improve and extend the project:

1. **Compare additional classification models:** Evaluate Random Forest, Logistic Regression, and Support Vector Machines to compare their performance with XGBoost.

2. **Improve preprocessing during cross-validation:** Use a Scikit-learn pipeline so that imputation is fitted separately within each cross-validation fold.

3. **Investigate class imbalance:** Explore class weighting and other approaches to determine whether they improve performance for the Introvert class.

4. **Explore additional hyperparameters:** Test a wider range of XGBoost settings to determine whether further improvements are possible.

5. **Evaluate model stability:** Repeat the evaluation using different stratified validation splits to see whether the model produces consistent results.

6. **Investigate prediction errors:** Examine incorrectly classified observations to better understand which records are difficult for the model to distinguish.

7. **Explore feature engineering:** Investigate whether combinations of existing features or additional features could improve classification.

## How to reproduce your results

The following instructions explain how to obtain the data, install the required packages, and run the notebook to reproduce the project results.

### 1. Obtain the data

Download the dataset from the Kaggle competition:

[Predict the Introverts from the Extroverts – Competition Data](https://www.kaggle.com/competitions/playground-series-s5e7/data)

Download the following files:

- `train.csv`
- `test.csv`
- `sample_submission.csv`

Place the downloaded files in the same project directory as the Jupyter Notebook.

The CSV datasets should remain local and should not be uploaded to the public GitHub repository.

### 2. Install the required packages

### Software and Hardware Environment

The project was developed using Python 3.14.4 in a Jupyter Notebook environment running on Linux through Windows Subsystem for Linux 2 (WSL2).

**Hardware environment:**
- Operating system: Linux (WSL2)
- Available CPU cores: 16

**Software and library versions:**

| Software/Library | Version |
|---|---|
| Python | 3.14.4 |
| Pandas | 3.1.1 |
| NumPy | 2.5.4 |
| Matplotlib | 3.11.2 |
| Scikit-learn | 1.9.1 |
| XGBoost | 3.4.1 |

Pandas and NumPy were used for data manipulation and numerical operations. Matplotlib was used for data visualization. Scikit-learn supported preprocessing, data splitting, hyperparameter tuning, and model evaluation. XGBoost was used to build the classification model.

Install the required packages using:

```bash
python3 -m pip install pandas numpy matplotlib scikit-learn xgboost jupyter
```

### 3. Open the project directory

Clone or download the GitHub repository and navigate to the project directory.

```bash
cd Introverts_Extroverts
```

### 4. Start Jupyter Notebook

Run the following command:

```bash
jupyter notebook
```

Open the notebook named:

`Introverts_Extroverts.ipynb`

### 5. Run the notebook

Run all cells from beginning to end in their original order.

The notebook performs the following operations:

1. Loads the training and test datasets.
2. Inspects the dataset structure and missing values.
3. Performs exploratory data analysis and visualization.
4. Cleans and preprocesses the data.
5. Encodes categorical features and the target variable.
6. Splits the labeled data into training and validation subsets.
7. Trains and evaluates the majority-class baseline.
8. Trains the original XGBoost model.
9. Performs hyperparameter tuning using GridSearchCV.
10. Evaluates the tuned model using validation metrics.
11. Displays the confusion matrix and feature-importance results.
12. Retrains the selected model using all labeled training records.
13. Generates predictions for the competition test dataset.
14. Saves the final predictions in `submission.csv`.

Running the notebook in order should reproduce the validation results and generate the final submission file, provided that the same dataset files, random-state settings, and compatible software environment are used.

## Overview of files

The repository contains the main Jupyter Notebook, project documentation, and visualization files.

| File or Directory | Description |
|---|---|
| `README.md` | Provides the project overview, dataset description, preprocessing decisions, results, conclusions, and reproduction instructions. |
| `Introverts_Extroverts.ipynb` | Main notebook containing data loading, cleaning, exploratory data analysis, visualizations, preprocessing, XGBoost training, hyperparameter tuning, evaluation, and final predictions. |
| `figures/` | Contains the PNG figures used in the README to display numerical distributions, categorical comparisons, the confusion matrix, and feature importance. |
| `.gitignore` | Specifies local datasets, generated submission files, virtual environments, and notebook checkpoints that should not be tracked by Git. |

The following files are used locally but are not included in the public GitHub repository:

| Local File | Description |
|---|---|
| `train.csv` | Kaggle training dataset containing the predictor features and target variable. |
| `test.csv` | Kaggle test dataset used to generate final predictions. |
| `sample_submission.csv` | Kaggle example showing the required submission format. |
| `submission.csv` | Generated file containing the final model predictions. |

## Citations

1. Kaggle. *Predict the Introverts from the Extroverts – Playground Series, Season 5, Episode 7.*  
   https://www.kaggle.com/competitions/playground-series-s5e7

2. Scikit-learn Developers. *Scikit-learn Documentation.*  
   https://scikit-learn.org/stable/

3. Scikit-learn Developers. *DummyClassifier Documentation.*  
   https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html

4. Scikit-learn Developers. *GridSearchCV Documentation.*  
   https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html

5. XGBoost Developers. *XGBoost Documentation.*  
   https://xgboost.readthedocs.io/en/stable/
