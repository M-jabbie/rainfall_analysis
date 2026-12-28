# Rainfall prediction with machine learning

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)

from app.configuration.data_paths import CLEAN_DATA_PATH


def load_model_data() -> pd.DataFrame:
    """Load clean rainfall data and prepare features for modeling."""
    data = pd.read_csv(CLEAN_DATA_PATH)
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date")

    features: list[str] = []
    for days_back in [1, 2, 3, 4, 5]:
        name = f"rain_{days_back}_days_ago"
        data[name] = data["rainfall"].shift(days_back)
        features.append(name)

    data = data.dropna()
    data["rained"] = (data["rainfall"] > 0).astype(int)

    return data


def show_errors(name: str, actual: pd.Series, predicted) -> None:
    """Print regression error measures."""
    mae = mean_absolute_error(actual, predicted)
    rmse = mean_squared_error(actual, predicted) ** 0.5
    print(name, "- MAE:", round(mae, 2), "mm, RMSE:", round(rmse, 2), "mm")


def show_scores(name: str, actual: pd.Series, predicted) -> None:
    """Print classification scores."""
    print(name)
    print("  Accuracy: ", round(accuracy_score(actual, predicted), 2))
    print("  Precision:", round(precision_score(actual, predicted, zero_division=0), 2))
    print("  Recall:   ", round(recall_score(actual, predicted, zero_division=0), 2))
    print("  F1-score:", round(f1_score(actual, predicted, zero_division=0), 2))


def run_models() -> dict:
    """Train and evaluate regression and classification rainfall models."""
    data = load_model_data()

    features = [
        "rain_1_days_ago",
        "rain_2_days_ago",
        "rain_3_days_ago",
        "rain_4_days_ago",
        "rain_5_days_ago",
    ]

    split = int(len(data) * 0.8)
    if split == 0 or split == len(data):
        raise ValueError("Not enough rainfall rows to create training and testing sets.")

    train = data.iloc[:split]
    test = data.iloc[split:]

    print("Training days:", len(train))
    print("Testing days:", len(test))

    print("\nREGRESSION RESULTS (lower is better)")
    show_errors("Baseline (5 days ago)", test["rainfall"], test["rain_5_days_ago"])

    linear = LinearRegression()
    linear.fit(train[features], train["rainfall"])
    show_errors("Linear Regression", test["rainfall"], linear.predict(test[features]))

    forest = RandomForestRegressor(n_estimators=100, random_state=42)
    forest.fit(train[features], train["rainfall"])
    show_errors("Random Forest", test["rainfall"], forest.predict(test[features]))

    print("\nCLASSIFICATION RESULTS (higher is better)")
    always_rain = [1] * len(test)
    show_scores("Baseline (always rain)", test["rained"], always_rain)

    logistic = LogisticRegression(max_iter=1000)
    logistic.fit(train[features], train["rained"])
    show_scores("Logistic Regression", test["rained"], logistic.predict(test[features]))

    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(train[features], train["rained"])
    show_scores("Random Forest", test["rained"], classifier.predict(test[features]))

    return {
        "linear_regression": linear,
        "random_forest_regressor": forest,
        "logistic_regression": logistic,
        "random_forest_classifier": classifier,
    }


def predict_rainfall(rainfall_history: list[float], models: dict | None = None) -> dict:
    """Predict rainfall from the five previous daily rainfall values.

    The values must be in this order:
    [rainfall 1 day ago, 2 days ago, 3 days ago, 4 days ago, 5 days ago]
    """
    if len(rainfall_history) != 5:
        raise ValueError("Enter exactly five previous rainfall values.")

    if any(value < 0 for value in rainfall_history):
        raise ValueError("Rainfall values cannot be negative.")

    if models is None:
        models = run_models()

    features = [
        "rain_1_days_ago",
        "rain_2_days_ago",
        "rain_3_days_ago",
        "rain_4_days_ago",
        "rain_5_days_ago",
    ]
    input_data = pd.DataFrame([rainfall_history], columns=features)

    linear_amount = float(models["linear_regression"].predict(input_data)[0])
    forest_amount = float(models["random_forest_regressor"].predict(input_data)[0])
    logistic_rain = int(models["logistic_regression"].predict(input_data)[0])
    forest_rain = int(models["random_forest_classifier"].predict(input_data)[0])

    prediction = {
        "linear_predicted_rainfall_mm": max(0.0, linear_amount),
        "random_forest_predicted_rainfall_mm": max(0.0, forest_amount),
        "logistic_predicted_rained": logistic_rain,
        "random_forest_predicted_rained": forest_rain,
    }

    return {**prediction, **describe_rainfall_prediction(prediction)}


def describe_rainfall_prediction(prediction: dict) -> dict:
    """Convert model outputs into a simple prediction people can understand."""
    linear_rain = bool(prediction["logistic_predicted_rained"])
    forest_rain = bool(prediction["random_forest_predicted_rained"])
    rain_votes = int(linear_rain) + int(forest_rain)
    will_rain = rain_votes >= 1

    regression_amount = (
        prediction["linear_predicted_rainfall_mm"]
        + prediction["random_forest_predicted_rainfall_mm"]
    ) / 2
    predicted_amount = round(max(0.0, regression_amount), 1)

    if not will_rain:
        message = "No rain is expected."
        rainfall_level = "No rain"
    elif predicted_amount < 2.5:
        message = f"Light rain is expected, around {predicted_amount:.1f} mm."
        rainfall_level = "Light rain"
    elif predicted_amount < 10:
        message = f"Moderate rain is expected, around {predicted_amount:.1f} mm."
        rainfall_level = "Moderate rain"
    elif predicted_amount < 50:
        message = f"Heavy rain is expected, around {predicted_amount:.1f} mm."
        rainfall_level = "Heavy rain"
    else:
        message = f"Very heavy rain is expected, around {predicted_amount:.1f} mm."
        rainfall_level = "Very heavy rain"

    if rain_votes == 2:
        agreement = "Both rain models agree that rain is likely."
    elif rain_votes == 1:
        agreement = "The rain models disagree, so there is some uncertainty."
    else:
        agreement = "Both rain models agree that rain is unlikely."

    return {
        "will_rain": will_rain,
        "predicted_amount_mm": predicted_amount,
        "rainfall_level": rainfall_level,
        "message": message,
        "agreement": agreement,
    }


if __name__ == "__main__":
    run_models()
