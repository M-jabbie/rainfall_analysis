# Cleaning the rainfall data and removing outliers

import pandas as pd

from app.configuration.data_paths import CLEAN_DATA_PATH, UNCLEAN_DATA_PATH


def clean_rainfall() -> pd.DataFrame:
    """Clean rainfall data and save it to the configured clean-data path."""
    data = pd.read_csv(UNCLEAN_DATA_PATH)
    print("Rows at the start:", len(data))

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["rainfall"] = pd.to_numeric(data["rainfall"], errors="coerce")

    print("Empty values found:", data.isna().sum().sum())
    data = data.dropna()

    print("Repeated dates found:", data["date"].duplicated().sum())
    data = data.drop_duplicates(subset="date")

    print("Negative values found:", (data["rainfall"] < 0).sum())
    data = data[data["rainfall"] >= 0]
    data = data.sort_values("date")

    q1 = data["rainfall"].quantile(0.25)
    q3 = data["rainfall"].quantile(0.75)
    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr
    print("Lower limit:", round(lower_limit, 2))
    print("Upper limit:", round(upper_limit, 2))

    inside = data["rainfall"].between(lower_limit, upper_limit)
    print("Outliers found:", (~inside).sum())
    data = data[inside]

    print("Rows at the end:", len(data))
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(CLEAN_DATA_PATH, index=False)

    return data


if __name__ == "__main__":
    clean_rainfall()
