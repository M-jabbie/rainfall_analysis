# Rainfall Analysis

A Python project that cleans rainfall data, creates visualizations, trains machine-learning models, and provides a plain-language rainfall forecast.

## Features

- Loads and cleans unclean rainfall data
- Removes missing values, duplicate dates, negative rainfall values, and IQR outliers
- Creates a histogram, boxplot, scatter plots, and correlation heatmap
- Trains regression and classification models
- Predicts the expected rainfall amount and whether rain is likely
- Provides human-readable forecast summaries

## Project Structure

```text
Rainfall analysis/
├── app/
│   ├── configuration/
│   │   └── data_paths.py
│   ├── data_modeling/
│   │   └── rainfall_model.py
│   ├── data_visualization/
│   │   └── rainfall_visualizations.py
│   └── pre_processing/
│       └── rainfall_cleaning.py
├── clean_data/
│   └── rainfall_clean.csv
├── unclean_data/
│   └── rainfall.csv
├── images/
├── main.py
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or newer
- Windows, macOS, or Linux

Python packages are listed in `requirements.txt`:

- pandas
- scikit-learn
- matplotlib
- seaborn
- FastAPI
- Uvicorn

## Installation

Open a terminal in the project folder.

### Windows

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Input Data

The raw data is loaded from:

```text
unclean_data/rainfall.csv
```

The cleaned data is saved to:

```text
clean_data/rainfall_clean.csv
```

Both paths are defined in `app/configuration/data_paths.py`. The CSV must contain:

| Column     | Description                          |
| ---------- | ------------------------------------ |
| `date`     | Date in a format pandas can read     |
| `rainfall` | Daily rainfall amount in millimeters |

## Running the Project

Run the complete Python entry point:

### Windows

```powershell
.venv\Scripts\python main.py
```

### macOS/Linux

```bash
source .venv/bin/activate
python main.py
```

The `main.py` file trains the models and prints a human-readable rainfall forecast.

## Making a Rainfall Prediction

Change the five values in `main.py`:

```python
new_rainfall_history = [12.5, 8.2, 0.0, 3.7, 21.1]
```

The values must be in this order:

```text
[1 day ago, 2 days ago, 3 days ago, 4 days ago, 5 days ago]
```

Example forecast:

```text
TODAY'S RAINFALL FORECAST
Forecast: Heavy rain is expected, around 15.3 mm.
Rain status: Rain is likely
Forecast level: Heavy rain
Model agreement: Both rain models agree that rain is likely.
```

## Generated Charts

When the visualization function is enabled, charts are saved in:

```text
images/
```

The project creates:

- `histogram.png`
- `boxplot.png`
- `scatter_1_day.png`
- `scatter_5_days.png`
- `heatmap.png`

## Running Individual Modules

Clean the raw data:

```bash
python app/pre_processing/rainfall_cleaning.py
```

Create the charts:

```bash
python app/data_visualization/rainfall_visualizations.py
```

Train and test the models:

```bash
python app/data_modeling/rainfall_model.py
```

## Machine-Learning Models

The project uses:

- Linear Regression for rainfall amount
- Random Forest Regressor for rainfall amount
- Logistic Regression for rain/no-rain classification
- Random Forest Classifier for rain/no-rain classification

It uses an 80/20 chronological train-test split, so earlier dates are used for training and later dates are used for testing.
