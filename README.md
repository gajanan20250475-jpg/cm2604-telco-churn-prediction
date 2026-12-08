# Telco Customer Churn Prediction (CM2604)

Predicting customer churn with KNN, Logistic Regression and Random Forest.

## Dataset
Telco Customer Churn (Kaggle), 7043 customers, 21 columns.
File: `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## What the script does
1. Cleans the data (TotalCharges fix, drop customerID)
2. EDA plots saved in `figures/`
3. Preprocessing pipeline (scaling + one-hot encoding)
4. Trains 3 models, default and tuned (GridSearchCV, 5-fold CV)
5. Evaluates with accuracy, precision, recall, F1, ROC-AUC
6. Fairness check by gender and senior citizen

## How to run
```bash
pip install -r requirements.txt
python churn_analysis.py
```

Outputs are saved in `figures/` and `results/`.

## Author
gajanan-01 (repo owned by gajanan20250475-jpg)