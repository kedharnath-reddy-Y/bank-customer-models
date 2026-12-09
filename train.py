import json

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split
from tensorflow import keras

from preprocess import FEATURES, MODEL_DIR, SALARY_SCALE, load_data, make_preprocessor


def make_model(input_size, activation, loss):
    model = keras.Sequential([
        keras.Input(shape=(input_size,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1, activation=activation),
    ])
    model.compile(optimizer="adam", loss=loss)
    return model


def fit_model(model, x_train, y_train, x_valid, y_valid):
    early_stop = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    model.fit(
        x_train, y_train,
        validation_data=(x_valid, y_valid),
        epochs=40, batch_size=64, callbacks=[early_stop], verbose=2,
    )


def churn_metrics(actual, scores):
    return {
        "ROC AUC": roc_auc_score(actual, scores),
        "Average precision": average_precision_score(actual, scores),
    }


def main():
    keras.utils.set_random_seed(42)
    data = load_data()

    # Only validation data controls early stopping. Test data is used at the end.
    train, remaining = train_test_split(data, test_size=0.4, stratify=data["Exited"], random_state=42)
    valid, test = train_test_split(remaining, test_size=0.5, stratify=remaining["Exited"], random_state=42)

    preprocessor = make_preprocessor()
    x_train = preprocessor.fit_transform(train[FEATURES])
    x_valid = preprocessor.transform(valid[FEATURES])
    x_test = preprocessor.transform(test[FEATURES])
    input_size = x_train.shape[1]

    print("Training the churn model")
    churn = make_model(input_size, "sigmoid", "binary_crossentropy")
    fit_model(churn, x_train, train["Exited"], x_valid, valid["Exited"])
    churn_scores = churn.predict(x_test, verbose=0).ravel()

    churn_baseline = LogisticRegression()
    churn_baseline.fit(x_train, train["Exited"])
    baseline_scores = churn_baseline.predict_proba(x_test)[:, 1]

    print("Training the salary model")
    salary = make_model(input_size, "linear", "mean_absolute_error")
    fit_model(salary, x_train, train["EstimatedSalary"] / SALARY_SCALE,
              x_valid, valid["EstimatedSalary"] / SALARY_SCALE)
    salary_predictions = salary.predict(x_test, verbose=0).ravel() * SALARY_SCALE

    median_salary = train["EstimatedSalary"].median()
    salary_baseline = [median_salary] * len(test)
    report = {
        "rows": {"Training": len(train), "Validation": len(valid), "Test": len(test)},
        "test_customers": {"Stayed": int((test["Exited"] == 0).sum()),
                           "Left": int((test["Exited"] == 1).sum())},
        "churn": {
            "Neural network": churn_metrics(test["Exited"], churn_scores),
            "Logistic regression": churn_metrics(test["Exited"], baseline_scores),
        },
        "salary": {
            "Neural network": mean_absolute_error(test["EstimatedSalary"], salary_predictions),
            "Training median": mean_absolute_error(test["EstimatedSalary"], salary_baseline),
        },
    }
    print(json.dumps(report, indent=2))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.joblib")
    churn.save(MODEL_DIR / "churn.keras")
    salary.save(MODEL_DIR / "salary.keras")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved models and test results to {MODEL_DIR}")


if __name__ == "__main__":
    main()
