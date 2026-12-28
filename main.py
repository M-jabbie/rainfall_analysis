import pandas as pd
from app.data_modeling.rainfall_model import (
    describe_rainfall_prediction,
    predict_rainfall,
    run_models,
)
from app.data_visualization.rainfall_visualizations import create_visualizations
from app.pre_processing.rainfall_cleaning import clean_rainfall



def main() -> None:
    clean_rainfall()
    create_visualizations(show=True)

    models = run_models()

    # Enter five new/previous rainfall values in this order:
    # [1 day ago, 2 days ago, 3 days ago, 4 days ago, 5 days ago]
    new_rainfall_history = [12.5, 8.2, 0.0, 3.7, 21.1]

    prediction = predict_rainfall(new_rainfall_history, models)
    forecast = describe_rainfall_prediction(prediction)

    print("\nTODAY'S RAINFALL FORECAST")
    print(f"Forecast: {forecast['message']}")
    print(f"Rain status: {'Rain is likely' if forecast['will_rain'] else 'Rain is unlikely'}")
    print(f"Forecast level: {forecast['rainfall_level']}")
    print(f"Model agreement: {forecast['agreement']}")


if __name__ == "__main__":
    main()