import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)


# ============================================================
# CREDIT SCORING MODEL
# ============================================================

print("=" * 70)
print("CREDIT SCORING MODEL")
print("=" * 70)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\nLoading German Credit Dataset...")

try:
    data = fetch_openml(
        name="credit-g",
        version=1,
        as_frame=True
    )

    X = data.data.copy()
    y = data.target.copy()

except Exception as e:
    print("\nDataset could not be downloaded.")
    print("Please check your internet connection.")
    print("Error:", e)
    raise SystemExit


print("Dataset loaded successfully!")
print("Number of records:", X.shape[0])
print("Number of features:", X.shape[1])


# ============================================================
# 2. PREPARE TARGET
# ============================================================

# German Credit target contains:
# good = good credit
# bad  = bad credit

y = y.astype(str).str.lower().map({
    "good": 1,
    "bad": 0
})

if y.isnull().any():
    print("Target conversion failed.")
    raise SystemExit

print("\nTarget Classes:")
print("Good Credit:", int((y == 1).sum()))
print("Bad Credit :", int((y == 0).sum()))


# ============================================================
# 3. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ============================================================

numeric_features = X.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNumerical Features:", len(numeric_features))
print("Categorical Features:", len(categorical_features))


# ============================================================
# 4. PREPROCESSING
# ============================================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)


# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))


# ============================================================
# 6. DEFINE MACHINE LEARNING MODELS
# ============================================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )
}


# ============================================================
# 7. TRAIN AND EVALUATE MODELS
# ============================================================

results = {}
trained_models = {}

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print(model_name)
    print("=" * 70)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)
    y_probability = pipeline.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )
    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )
    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )
    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    results[model_name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    }

    trained_models[model_name] = pipeline

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Bad Credit", "Good Credit"],
            zero_division=0
        )
    )


# ============================================================
# 8. MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results).T

print("\n")
print("=" * 70)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 70)

print(results_df.round(4))


# ============================================================
# 9. FIND BEST MODEL
# ============================================================

best_model_name = results_df["ROC-AUC"].idxmax()
best_model_score = results_df.loc[
    best_model_name,
    "ROC-AUC"
]

print("\n")
print("=" * 70)
print("BEST MODEL")
print("=" * 70)

print("Best Model:", best_model_name)
print(f"Best ROC-AUC: {best_model_score:.2%}")


# ============================================================
# 10. ACCURACY COMPARISON CHART
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    results_df.index,
    results_df["Accuracy"] * 100
)

plt.title("Credit Scoring Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

plt.xticks(rotation=15)

for i, value in enumerate(results_df["Accuracy"] * 100):
    plt.text(
        i,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("model_accuracy_comparison.png", dpi=300)
plt.show()


# ============================================================
# 11. ALL METRICS COMPARISON
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score",
    "ROC-AUC"
]

results_df[metrics].plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Credit Scoring Model Performance")
plt.xlabel("Machine Learning Models")
plt.ylabel("Score")
plt.ylim(0, 1)

plt.xticks(rotation=15)
plt.legend(loc="lower right")

plt.tight_layout()
plt.savefig("model_performance_comparison.png", dpi=300)
plt.show()


# ============================================================
# 12. CONFUSION MATRIX FOR BEST MODEL
# ============================================================

best_model = trained_models[best_model_name]

best_predictions = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions
)

print("\n")
print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Bad Credit", "Good Credit"]
)

disp.plot()

plt.title(
    f"Confusion Matrix - {best_model_name}"
)

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()


# ============================================================
# 13. ROC CURVES
# ============================================================

plt.figure(figsize=(10, 7))

for model_name, pipeline in trained_models.items():

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    auc_score = roc_auc_score(
        y_test,
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc_score:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("roc_curve_comparison.png", dpi=300)
plt.show()


# ============================================================
# 14. SAMPLE CREDIT PREDICTION
# ============================================================

sample_patient = X_test.iloc[[0]]

sample_prediction = best_model.predict(
    sample_patient
)[0]

sample_probability = best_model.predict_proba(
    sample_patient
)[0][1]


print("\n")
print("=" * 70)
print("SAMPLE CREDIT PREDICTION")
print("=" * 70)

if sample_prediction == 1:
    print("Prediction: GOOD CREDIT")
else:
    print("Prediction: BAD CREDIT")

print(
    f"Probability of Good Credit: "
    f"{sample_probability:.2%}"
)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 70)

print("Dataset       : German Credit Dataset")
print("Models Used   : Logistic Regression, Decision Tree, Random Forest")
print("Best Model    :", best_model_name)
print(
    f"Best ROC-AUC  : {best_model_score:.2%}"
)

print("\nGenerated Files:")
print("- model_accuracy_comparison.png")
print("- model_performance_comparison.png")
print("- confusion_matrix.png")
print("- roc_curve_comparison.png")

print("\nNote:")
print(
    "This project is for educational purposes only "
    "and should not be used as the sole basis for real financial decisions."
)