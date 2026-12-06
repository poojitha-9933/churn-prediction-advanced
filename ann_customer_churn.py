
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

print("Loading customer churn dataset...")

data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Dataset loaded successfully!")
print("Total records:", len(data))

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

data = data.dropna()
data = data.drop("customerID", axis=1)

X = data.drop("Churn", axis=1)
y = data["Churn"].map({"No": 0, "Yes": 1})

numeric_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_columns = X.select_dtypes(
    include=["object"]
).columns

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_columns),
        ("categorical",
         OneHotEncoder(handle_unknown="ignore",
                       sparse_output=False),
         categorical_columns)
    ]
)

X_train = preprocessor.fit_transform(X_train)
X_test = preprocessor.transform(X_test)

X_train = np.asarray(X_train, dtype="float32")
X_test = np.asarray(X_test, dtype="float32")

y_train = np.asarray(y_train, dtype="float32")
y_test = np.asarray(y_test, dtype="int32")

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(classes[i]): float(weights[i])
    for i in range(len(classes))
}

neuron_values = [5, 10, 20, 50]
results = []

best_10_model = None

for neurons in neuron_values:

    print("\nTraining ANN with", neurons, "hidden neurons")

    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(neurons, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    start_time = time.time()

    model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        class_weight=class_weights,
        verbose=0
    )

    training_time = time.time() - start_time

    predictions = model.predict(X_test, verbose=0)
    predictions = (predictions >= 0.5).astype(int).flatten()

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
        "Hidden Neurons": neurons,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Training Time": training_time
    })

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 Score:", round(f1, 3))
    print("Training Time:", round(training_time, 2), "seconds")

    if neurons == 10:
        best_10_model = model

results_df = pd.DataFrame(results)

print("\nANN MODEL PERFORMANCE COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv("ANN_Model_Comparison.csv", index=False)

best_10_model.save("ANN_10_Neurons.keras")

joblib.dump(preprocessor, "ANN_Preprocessor.pkl")

plt.figure(figsize=(9, 5))

plt.plot(
    results_df["Hidden Neurons"],
    results_df["Accuracy"] * 100,
    marker="o",
    label="Accuracy"
)

plt.plot(
    results_df["Hidden Neurons"],
    results_df["F1 Score"] * 100,
    marker="s",
    label="F1 Score"
)

plt.xlabel("Number of Hidden Neurons")
plt.ylabel("Performance (%)")
plt.title("ANN Performance Comparison")
plt.xticks(neuron_values)
plt.legend()
plt.grid(True)

plt.savefig("ANN_Performance_Comparison.png")
plt.show()

print("\nANN PROJECT COMPLETED!")
print("Saved model: ANN_10_Neurons.keras")
print("Saved results: ANN_Model_Comparison.csv")
print("Saved graph: ANN_Performance_Comparison.png")
