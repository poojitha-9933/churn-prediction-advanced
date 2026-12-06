
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

np.random.seed(42)

print("Creating number sequences...")

X = []
y = []

for i in range(1000):
    start = np.random.randint(1, 100)
    sequence = np.arange(start, start + 5)

    X.append(sequence)
    y.append(start + 5)

X = np.array(X, dtype="float32")
y = np.array(y, dtype="float32")

X = X.reshape((X.shape[0], X.shape[1], 1))

X = X / 100.0
y = y / 100.0

print("Dataset created successfully!")
print("Input shape:", X.shape)
print("Output shape:", y.shape)

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

hidden_units = [8, 16, 32]

results = []

best_model = None

for units in hidden_units:

    print("\nTraining RNN with", units, "hidden units")

    model = Sequential([
        Input(shape=(5, 1)),
        SimpleRNN(units, activation="tanh"),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mae"]
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    start_time = time.time()

    history = model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=0
    )

    training_time = time.time() - start_time

    test_loss, test_mae = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    predictions = model.predict(X_test, verbose=0)

    results.append({
        "Hidden Units": units,
        "Test Loss": test_loss,
        "Test MAE": test_mae,
        "Training Time": training_time
    })

    print("Test Loss:", round(test_loss, 5))
    print("Test MAE:", round(test_mae, 5))
    print("Training Time:", round(training_time, 2), "seconds")

    if units == 16:
        best_model = model

results_df = pd.DataFrame(results)

print("\nRNN PERFORMANCE COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "RNN_Model_Comparison.csv",
    index=False
)

best_model.save("RNN_16_Units.keras")

plt.figure(figsize=(8, 5))

plt.plot(
    results_df["Hidden Units"],
    results_df["Test Loss"],
    marker="o",
    label="Test Loss"
)

plt.plot(
    results_df["Hidden Units"],
    results_df["Test MAE"],
    marker="s",
    label="Test MAE"
)

plt.xlabel("Number of Hidden Units")
plt.ylabel("Error")
plt.title("RNN Performance Comparison")
plt.xticks(hidden_units)
plt.legend()
plt.grid(True)

plt.savefig("RNN_Performance_Graph.png")
plt.show()

print("\nNEXT NUMBER PREDICTIONS")

for i in range(5):
    prediction = best_model.predict(
        X_test[i:i+1],
        verbose=0
    )

    actual_number = y_test[i] * 100
    predicted_number = prediction[0][0] * 100

    print("Input Sequence:", X_test[i].flatten() * 100)
    print("Actual Next Number:", round(float(actual_number), 2))
    print("Predicted Next Number:", round(float(predicted_number), 2))
    print()

print("RNN PROJECT COMPLETED!")
