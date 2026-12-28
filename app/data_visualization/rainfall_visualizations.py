# Charts for the rainfall data

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from app.configuration.data_paths import CLEAN_DATA_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = PROJECT_ROOT / "images"


def load_rainfall_data() -> pd.DataFrame:
    """Load the clean rainfall data and add chart helper columns."""
    data = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["date"])

    data["month"] = data["date"].dt.strftime("%b")
    data["1_day_ago"] = data["rainfall"].shift(1)
    data["2_days_ago"] = data["rainfall"].shift(2)
    data["5_days_ago"] = data["rainfall"].shift(5)

    return data


def create_visualizations(show: bool = True) -> None:
    """Create and save rainfall charts from the clean dataset."""
    data = load_rainfall_data()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.hist(data["rainfall"], bins=12, edgecolor="black")
    plt.title("Histogram of Daily Rainfall")
    plt.xlabel("Rainfall (mm)")
    plt.ylabel("Number of days")
    plt.savefig(IMAGE_DIR / "histogram.png")
    if show:
        plt.show()
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=data, x="month", y="rainfall")
    plt.title("Rainfall by Month")
    plt.xlabel("Month")
    plt.ylabel("Rainfall (mm)")
    plt.savefig(IMAGE_DIR / "boxplot.png")
    if show:
        plt.show()
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(data["1_day_ago"], data["rainfall"])
    plt.title("Today compared with 1 day ago")
    plt.xlabel("Rainfall 1 day ago (mm)")
    plt.ylabel("Rainfall today (mm)")
    plt.savefig(IMAGE_DIR / "scatter_1_day.png")
    if show:
        plt.show()
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(data["5_days_ago"], data["rainfall"])
    plt.title("Today compared with 5 days ago")
    plt.xlabel("Rainfall 5 days ago (mm)")
    plt.ylabel("Rainfall today (mm)")
    plt.savefig(IMAGE_DIR / "scatter_5_days.png")
    if show:
        plt.show()
    plt.close()

    columns = ["rainfall", "1_day_ago", "2_days_ago", "5_days_ago"]
    correlation = data[columns].corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "heatmap.png")
    if show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    create_visualizations()
