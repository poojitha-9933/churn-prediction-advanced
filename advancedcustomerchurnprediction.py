import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)
from sklearn.inspection import permutation_importance
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("First Five Rows:")
print(data.head())
print("\nDataset Information:")
print(data.info())
print("\nMissing Values:")
print(data.isnull().sum())
data.drop("customerID", axis=1, inplace=True)
data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

data.drop_duplicates(inplace=True)

print("\nCleaned Dataset:")
print(data.head())


X = data.drop("Churn", axis=1)

y = data["Churn"].map({
    "Yes": 1,
    "No": 0
})



numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_columns = X.select_dtypes(
    include=["object"]
).columns



numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_columns),
    ("cat", categorical_pipeline, categorical_columns)
])



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)




models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "KNN": KNeighborsClassifier(),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    )
}


parameters = {

    "Logistic Regression": {
        "model__C": [0.1, 1, 10]
    },

    "Decision Tree": {
        "model__max_depth": [3, 5, 10],
        "model__min_samples_split": [2, 5]
    },

    "Random Forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, 10, None]
    },

    "KNN": {
        "model__n_neighbors": [3, 5, 7]
    },

    "Gradient Boosting": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [2, 3]
    }
}


results = []

best_model = None
best_model_name = ""
best_score = -1

for name, model in models.items():

    print("\nTraining Model:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    grid = GridSearchCV(
        pipeline,
        parameters[name],
        cv=5,
        scoring="f1",
        n_jobs=-1
    )

    start_time = time.time()

    grid.fit(X_train, y_train)

    training_time = time.time() - start_time

    trained_model = grid.best_estimator_

    predictions = trained_model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Training Time": training_time
    })

    print("Best Parameters:", grid.best_params_)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Training Time:", training_time)

    if f1 > best_score:

        best_score = f1
        best_model = trained_model
        best_model_name = name


# 11. Model Comparison

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\nMODEL LEADERBOARD")

print(results_df)

results_df.to_csv("model_comparison.csv", index=False)

print("\nBest Model:", best_model_name)
print("Best F1 Score:", best_score)


# 12. Confusion Matrix

best_predictions = best_model.predict(X_test)

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.title("Confusion Matrix - Best Model")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.show()


# 13. Classification Report

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        best_predictions,
        target_names=["No Churn", "Churn"]
    )
)


# 14. ROC-AUC Score

probabilities = best_model.predict_proba(X_test)[:, 1]

roc_score = roc_auc_score(y_test, probabilities)

print("ROC-AUC Score:", roc_score)


# 15. Feature Importance

importance = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=5,
    random_state=42,
    scoring="f1",
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": importance.importances_mean
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 10 CHURN FACTORS")

print(importance_df.head(10))

importance_df.to_csv(
    "feature_importance.csv",
    index=False
)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=importance_df.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.show()


# 16. Save Best Model

joblib.dump(
    best_model,
    "best_customer_churn_model.pkl"
)

print("\nBest Model Saved Successfully!")


# 17. Generate Evaluation Report

with open("ML_Evaluation_Report.txt", "w") as file:

    file.write("CUSTOMER CHURN PREDICTION REPORT\n")

    file.write("=" * 50 + "\n\n")

    file.write("PROJECT OBJECTIVE:\n")

    file.write(
        "To predict customer churn using machine learning.\n\n"
    )

    file.write("BEST PERFORMING MODEL:\n")

    file.write(best_model_name + "\n\n")

    file.write("MODEL COMPARISON:\n")

    file.write(results_df.to_string(index=False))

    file.write("\n\nCONFUSION MATRIX:\n")

    file.write(str(cm))

    file.write("\n\nCLASSIFICATION REPORT:\n")

    file.write(
        classification_report(
            y_test,
            best_predictions,
            target_names=["No Churn", "Churn"]
        )
    )

    file.write("\nROC-AUC SCORE:\n")

    file.write(str(roc_score))

    file.write("\n\nTOP 10 IMPORTANT FEATURES:\n")

    file.write(
        importance_df.head(10).to_string(index=False)
    )

    file.write("\n\nCONCLUSION:\n")

    file.write(
        "The best machine learning model was selected "
        "based on F1 Score. The model can help identify "
        "customers who may leave the company.\n"
    )

print("\nEvaluation Report Generated Successfully!")


# 18. Final Project Summary

print("\n========== FINAL PROJECT SUMMARY ==========")

print("Total Models Trained:", len(models))

print("Best Model:", best_model_name)

print("Accuracy:",
      accuracy_score(y_test, best_predictions))

print("Precision:",
      precision_score(y_test, best_predictions))

print("Recall:",
      recall_score(y_test, best_predictions))

print("F1 Score:",
      f1_score(y_test, best_predictions))

print("ROC-AUC:", roc_score)

print("\nAll Project Files Saved Successfully!")

print("PROJECT COMPLETED!")
