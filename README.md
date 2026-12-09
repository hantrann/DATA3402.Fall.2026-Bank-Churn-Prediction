# Bank Churn Prediction with Logistic Regression

This repository holds an attempt to predict which bank customers close their accounts, using logistic regression on the tabular data from the Kaggle challenge [Binary Classification with a Bank Churn Dataset (Playground Series S4E1)](https://www.kaggle.com/competitions/playground-series-s4e1).

## Overview

The task, as defined by the Kaggle challenge, is to use 10 features of a bank customer (credit score, country, gender, age, tenure, balance, number of products, whether they have a credit card, whether they are an active member, and estimated salary) to predict the probability that the customer leaves the bank. Submissions are scored on the area under the ROC curve (AUC). I set it up as a binary classification problem. I compared a single feature baseline (churn rate by number of products) to logistic regression on standardized features and picked the settings from a validation split of the training data. Logistic regression got an ROC AUC of 0.816 on my validation split and 0.813 on a held out test split (baseline 0.746). Top of Kaggle leaderboard is around 0.90. Most of that gap comes from one feature, number of products, whose effect on churn goes down then up so linear can’t capture it.
## Summary of Work Done

### Data

* **Type:** CSV file of customer features. The output is the `Exited` flag (1 = closed the account, 0 = stayed) in the last column.
* **Size:** `train.csv` has 165,034 rows × 14 columns (11.8 MB). `test.csv` has 110,023 rows without the target (7.7 MB).
* **Origin:** synthetic. Kaggle generated it with a deep learning model trained on the original [Bank Customer Churn Prediction](https://www.kaggle.com/datasets/shubhammeshram579/bank-customer-churn-prediction) dataset.
* **Instances:** Kaggle's `train.csv` is split (stratified) into 60% train (99,020), 20% validation (33,007), and 20% test (33,007). Kaggle's `test.csv` is only used to make the submission.
* **Class balance:** 21.2% of customers exited, so about 4:1.

#### Preprocessing / Clean up

* No missing values and no "unknown" codes.
* Dropped the identifiers `CustomerId` and `Surname`. Because the data is synthetic they aren't unique (23k CustomerIds and 2.8k surnames across 165k rows), but they still identify rows rather than describe the customer. `id` is kept aside for the submission file and is never used as an input.
* Rounded `Age` to whole years (two rows had values like 32.34). Converted `HasCrCard` and `IsActiveMember` from float to 0/1 ints.
* Added a `ZeroBalance` flag, because 54% of customers have a balance of exactly 0 and that group behaves differently.
* One-hot encoded `Geography` (3 columns) and `Gender` (kept only `Gender_Male`), which gives 13 input columns.
* Removed no rows. I looked at every feature for outliers (values that look broken, not just values in the tail). Everything is in a plausible range: age 18–92, credit score 350–850. The 16 rows with a salary under 100 are odd but harmless, so I kept them.
* Standardized the 6 numerical columns (mean 0, std 1). Logistic regression needs this because Balance goes up to 251,000 while NumOfProducts only goes to 4. The scaler is fit on the training split only.

#### Data Visualization

All comparison histograms are normalized per class and use the same bin edges for both classes.

![Age](figures/hist_age.png)

Age is the clearest continuous feature. Customers who leave are older, peaking around 45–50 compared with about 35 for customers who stay.

![Churn rate by category](figures/churn_rate_categorical.png)

`NumOfProducts` is a very strong feature, and it is not monotonic. Churn is 35% with 1 product, only 6% with 2, and about 88% with 3 or 4. Customers in Germany and inactive members also churn much more often.

![Other numerical features](figures/hist_numerical.png)

Credit score and estimated salary look almost the same for both classes. Balance mostly matters through the spike at zero, which is larger for customers who stay.

### Problem Formulation

* **Input:** 13 columns: CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary, ZeroBalance, Geography_France/Germany/Spain, Gender_Male.
* **Output:** the probability that the customer exits.
* **Models:**
  * *Baseline:* the churn rate of the customer's NumOfProducts group, measured on the training split. No machine learning. It is the score the model has to beat.
  * *Logistic regression* (scikit-learn, `lbfgs` solver). It models the log-odds of churning as a weighted sum of the features. I chose it because it is simple, fast, and its coefficients can be read directly.
* **Loss and hyperparameters:** log-loss (binary cross-entropy) with L2 regularization, `C = 1`, `max_iter = 1000`. I also tested `class_weight="balanced"`.

### Training

* **Software/hardware:** Python 3, pandas, scikit-learn 1.9, run on a 2-core CPU. Training takes under a second (20 solver iterations), and all three notebooks run in about 20 seconds.
* **Choosing `C`:** I scanned C from 0.0001 to 100. Only the strongest regularization (0.0001) hurt. Everything from 0.001 up gave the same validation AUC (0.816), so I kept the default C = 1.

![AUC vs C](figures/lr_auc_vs_C.png)

* **Training curve:** logistic regression isn't trained in epochs, so instead I show a learning curve: AUC as the model gets more training rows. Train and validation AUC meet after a few thousand rows and stay flat, so more data wouldn't help. The limit is the linear model itself.

![Learning curve](figures/lr_learning_curve.png)

* **Difficulties:**
  * *Accuracy is misleading.* Always predicting "stayed" is 79% accurate, so I report AUC and per-class recall.
  * *Class weights.* `class_weight="balanced"` raises recall for churners from 0.38 to 0.73, but it barely changes the AUC, because AUC only depends on how customers are ranked. The competition metric is AUC, so I kept the unweighted model.
  * *NumOfProducts.* The model gives it a negative coefficient ("more products → less churn"). That's right from 1 to 2 products, but wrong for 3–4 products, where churn is 88%.
  * *Correlated features.* ZeroBalance gets a positive coefficient, even though zero-balance customers churn less overall. That's because Balance and ZeroBalance overlap, so the model splits the effect between them, and the two coefficients can't be read one at a time.
  * *Noise.* Retraining on 5 different splits gives 0.8153 ± 0.0010. Differences smaller than about 0.002 are not meaningful.
  * *Identifiers.* Adding `CustomerId` and `Surname` back changed the AUC by only 0.0003, so there is no hidden leak.

### Performance Comparison

The key metric is ROC AUC (the competition metric). I also report recall per class at a probability cut of 0.5.

| Model | Validation AUC | Accuracy | Recall stayed (0) | Recall exited (1) |
|---|---|---|---|---|
| Baseline (NumOfProducts) | 0.746 | 0.804 | 0.997 | 0.086 |
| **Logistic regression** | **0.816** | **0.834** | 0.956 | 0.380 |
| Logistic regression, balanced weights | 0.817 | 0.756 | 0.763 | 0.728 |

Logistic regression on my held-out test split: **AUC = 0.813**. The final submission uses the same model, refit on all of `train.csv`.

![ROC curves](figures/roc_validation.png)

![Coefficients](figures/lr_coefficients.png)

### Conclusions

* Logistic regression beats the single-feature baseline by about 0.07 AUC, so combining features helps.
* The coefficients agree with the histograms: older customers, customers in Germany, women, and inactive members churn more. Credit score, salary, and tenure matter very little.
* Regularization strength, class weights, and more training data all barely change the AUC. The limit is that the model is linear, and the most important feature (NumOfProducts) has a U-shaped effect it can't represent.

### Future Work

* Treat NumOfProducts as a category (one-hot encode it), so logistic regression can give 3–4 products their own high churn. This is the most obvious fix.
* Add interaction terms, for example Age × IsActiveMember.
* Try a tree-based model (random forest or gradient boosting), which handles non-linear effects automatically, and compare it with the improved logistic regression.
* Use 5-fold cross-validation instead of one split.
* From a bank's point of view: pick a probability cut based on what a lost customer costs compared with a retention offer, rather than using 0.5.

## How to reproduce results

1. Install the packages (see Software Setup).
2. Download the data into `data/` (see Data below).
3. Run the notebooks in order, top to bottom: `01_data_exploration_and_cleaning.ipynb`, then `02_models.ipynb`, then `03_submission.ipynb`. Notebook 01 writes the cleaned files that 02 and 03 read. From the command line:
   ```
   jupyter nbconvert --to notebook --execute --inplace 01_data_exploration_and_cleaning.ipynb
   jupyter nbconvert --to notebook --execute --inplace 02_models.ipynb
   jupyter nbconvert --to notebook --execute --inplace 03_submission.ipynb
   ```
4. Upload `submission.csv` on the competition page ("Late Submission").

Any laptop is enough. Everything runs in under a minute.

### Overview of files in repository

```
.
├── README.md
├── requirements.txt
├── 01_data_exploration_and_cleaning.ipynb   # first look, feature table, outliers, class balance, all plots,
│                                            #   cleaning + one-hot, rescaling check; writes data/train_clean.csv and data/test_clean.csv
├── 02_models.ipynb                          # train/val/test split, scaling, baseline, logistic regression (C scan,
│                                            #   learning curve, class weights, coefficients), seed check, ROC curves, test-split result
├── 03_submission.ipynb                      # refit logistic regression on all of train, predict Kaggle test, write submission.csv
├── submission.csv                           # predictions for Kaggle's test.csv
├── figures/                                 # plots saved by the notebooks (used in this README)
├── results/
│   ├── validation_results.csv               # the performance table above
│   └── best_params.txt                      # chosen settings + AUCs, read by notebook 03
└── data/                                    # NOT in the repo: train.csv, test.csv, sample_submission.csv
                                             #   (+ the *_clean.csv files notebook 01 writes)
```

### Software Setup

* Python 3.14.2
* numpy, pandas, matplotlib, scikit-learn, jupyter

```
pip install -r requirements.txt
```

### Data

Download the three files from https://www.kaggle.com/competitions/playground-series-s4e1/data (you need a Kaggle account and have to accept the competition rules), and put them in `data/`. With the Kaggle API:

```
kaggle competitions download -c playground-series-s4e1 -p data
unzip data/playground-series-s4e1.zip -d data
```

Then run notebook 01, which does all the preprocessing and saves the cleaned data.

### Training

Run `02_models.ipynb`. It trains the models and writes `results/best_params.txt`. Then `03_submission.ipynb` refits the final model on all the data.

#### Performance Evaluation

`02_models.ipynb` prints the results table, draws the ROC curves, and evaluates the final model once on the held-out test split.

## Citations

* Walter Reade and Ashley Chow. *Binary Classification with a Bank Churn Dataset*. Kaggle, 2024. https://www.kaggle.com/competitions/playground-series-s4e1
* Original data: *Bank Customer Churn Prediction*, Kaggle dataset. https://www.kaggle.com/datasets/shubhammeshram579/bank-customer-churn-prediction
* F. Pedregosa et al. *Scikit-learn: Machine Learning in Python*. JMLR 12, 2011.
* F. Lee. *What Is Logistic Regression?* IBM Think, 2025. https://www.ibm.com/think/topics/logistic-regression
