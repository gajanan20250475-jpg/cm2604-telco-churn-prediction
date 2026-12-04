import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
FIG_DIR = "figures"
RES_DIR = "results"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Shape:", df.shape)
print(df.dtypes)

# Data cleaning
# fix TotalCharges (11 blank rows, all tenure 0)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", np.nan), errors="coerce")
print("Blank TotalCharges rows:", df["TotalCharges"].isna().sum())
print("Their tenure values:", df.loc[df["TotalCharges"].isna(), "tenure"].unique())
df["TotalCharges"] = df["TotalCharges"].fillna(0)

print("Duplicate customerIDs:", df["customerID"].duplicated().sum())
print("Missing values after cleaning:", df.isna().sum().sum())

df = df.drop(columns=["customerID"])
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# EDA
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True).round(3))
print(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2))

# class balance plot
plt.figure(figsize=(5, 4))
ax = sns.countplot(x="Churn", data=df)
ax.set_xticklabels(["No churn", "Churn"])
ax.set_title("Class distribution")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/eda_01_class_distribution.png", dpi=150)
plt.close()

# numeric features vs churn
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.histplot(data=df, x=col, hue="Churn", kde=True, ax=ax)
    ax.set_title(f"{col} by churn")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/eda_02_numeric_distributions.png", dpi=150)
plt.close()

# churn rate by categorical features
cat_cols = df.select_dtypes(include="object").columns.tolist() + ["SeniorCitizen"]
fig, axes = plt.subplots(4, 5, figsize=(22, 16))
axes = axes.flatten()
for ax, col in zip(axes, cat_cols):
    rate = df.groupby(col)["Churn"].mean() * 100
    sns.barplot(x=rate.index.astype(str), y=rate.values, ax=ax)
    ax.set_title(f"Churn rate (%) by {col}")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
for ax in axes[len(cat_cols):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/eda_03_churn_rate_by_category.png", dpi=150)
plt.close()

# correlation of numeric features
plt.figure(figsize=(6, 5))
sns.heatmap(df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn"]].corr(),
            annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation heatmap")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/eda_04_correlation_heatmap.png", dpi=150)
plt.close()

# key insights for the report
print(df.groupby("Contract")["Churn"].mean().round(3))
print(df.groupby("InternetService")["Churn"].mean().round(3))
print(df.groupby("PaymentMethod")["Churn"].mean().round(3))
print(df.groupby("Churn")[["tenure", "MonthlyCharges"]].mean().round(1))

# train test split
X = df.drop(columns=["Churn"])
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print("Train:", X_train.shape, "Test:", X_test.shape)
print("Churn rate train:", round(y_train.mean(), 3), "test:", round(y_test.mean(), 3))

# preprocessing: scale numeric, one-hot categorical
numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical_features = [c for c in X.columns if c not in numeric_features]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical_features),
])

# models and hyperparameter grids
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

models = {
    "KNN": (
        KNeighborsClassifier(),
        {
            "clf__n_neighbors": [5, 11, 15, 21, 31],
            "clf__weights": ["uniform", "distance"],
            "clf__p": [1, 2],
        },
    ),
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        {
            "clf__C": [0.01, 0.1, 1, 10, 100],
            "clf__penalty": ["l1", "l2"],
            "clf__solver": ["liblinear"],
            "clf__class_weight": [None, "balanced"],
        },
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [5, 10, None],
            "clf__min_samples_leaf": [1, 5, 10],
            "clf__class_weight": [None, "balanced"],
        },
    ),
}

# evaluation function
def evaluate(name, setting, pipe):
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Setting": setting,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
    }

# train default and tuned models
results = []
fitted = {}
best_params = []

for name, (clf, grid) in models.items():
    print("\n", name)

    # default settings
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)
    results.append(evaluate(name, "Default", pipe))

    # tuned with grid search (5 fold cv on train set)
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=2)
    gs.fit(X_train, y_train)
    print("Best params:", gs.best_params_)
    print("Best CV roc_auc:", round(gs.best_score_, 4))
    results.append(evaluate(name, "Tuned", gs.best_estimator_))
    fitted[name] = gs.best_estimator_
    best_params.append({"Model": name, "Best params": str(gs.best_params_),
                        "CV ROC-AUC": round(gs.best_score_, 4)})

results_df = pd.DataFrame(results).round(4)
print(results_df.to_string(index=False))
results_df.to_csv(f"{RES_DIR}/model_comparison.csv", index=False)
pd.DataFrame(best_params).to_csv(f"{RES_DIR}/best_hyperparameters.csv", index=False)

# confusion matrices (tuned models)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, pipe) in zip(axes, fitted.items()):
    cm = confusion_matrix(y_test, pipe.predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"])
    ax.set_title(f"{name} (tuned)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/eval_01_confusion_matrices.png", dpi=150)
plt.close()

# ROC curves (tuned models)
plt.figure(figsize=(6, 5))
for name, pipe in fitted.items():
    proba = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, proba):.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Chance")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves (tuned models)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/eval_02_roc_curves.png", dpi=150)
plt.close()

# metric comparison, default vs tuned
metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
plot_df = results_df.melt(id_vars=["Model", "Setting"], value_vars=metrics,
                          var_name="Metric", value_name="Score")
g = sns.catplot(data=plot_df, x="Metric", y="Score", hue="Model", col="Setting",
                kind="bar", height=4, aspect=1.3)
g.set(ylim=(0, 1))
g.savefig(f"{FIG_DIR}/eval_03_metric_comparison.png", dpi=150)
plt.close("all")

# random forest feature importance
rf = fitted["Random Forest"]
names = rf.named_steps["prep"].get_feature_names_out()
importances = pd.Series(rf.named_steps["clf"].feature_importances_, index=names)
importances = importances.sort_values(ascending=False).head(15)
importances.to_csv(f"{RES_DIR}/rf_top15_feature_importance.csv")

plt.figure(figsize=(8, 6))
sns.barplot(x=importances.values, y=[n.split("__")[-1] for n in importances.index])
plt.title("Random Forest: top 15 feature importances")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/eval_04_rf_feature_importance.png", dpi=150)
plt.close()

# fairness check: compare groups for the best tuned model
best_name = results_df[results_df["Setting"] == "Tuned"].sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
print("Best tuned model:", best_name)
test_pred = fitted[best_name].predict(X_test)

rows = []
for attr in ["gender", "SeniorCitizen"]:
    for grp in sorted(X_test[attr].unique()):
        mask = (X_test[attr] == grp).values
        rows.append({
            "Attribute": attr,
            "Group": grp,
            "n": int(mask.sum()),
            "Actual churn rate": round(float(y_test[mask].mean()), 3),
            "Predicted churn rate": round(float(test_pred[mask].mean()), 3),
            "Recall": round(float(recall_score(y_test[mask], test_pred[mask])), 3),
            "Precision": round(float(precision_score(y_test[mask], test_pred[mask])), 3),
        })

fair_df = pd.DataFrame(rows)
print(fair_df.to_string(index=False))
fair_df.to_csv(f"{RES_DIR}/fairness_check.csv", index=False)