# Student Performance Prediction using Linear Regression

A multiple linear regression model that predicts a student's **Performance Index** from study habits and past results, built with Python, pandas and scikit-learn.

## Overview

The notebook walks through a standard supervised-learning workflow: loading the data, exploring it, preparing features, training a linear regression model and evaluating it on held-out data.

## Dataset

- **File:** `Student_Performance.csv` (10,000 rows, 6 columns, no missing values)
- **Source:** Kaggle "Student Performance (Multiple Linear Regression)" dataset. Download it and place it in the `data/` folder (see [data/README.md](data/README.md)).

| Column | Type | Description |
|---|---|---|
| Hours Studied | int | Total hours studied per day |
| Previous Scores | int | Scores in previous tests |
| Extracurricular Activities | Yes/No | Participation in extracurricular activities |
| Sleep Hours | int | Average hours of sleep per day |
| Sample Question Papers Practiced | int | Number of practice papers attempted |
| **Performance Index** | float | **Target**: overall performance score |

## Workflow

1. **Load and inspect** the data with `shape`, `describe()` and `info()`.
2. **Data quality check:** 127 duplicate rows found; no null values.
3. **EDA:** histograms with KDE, pairplot, boxplots for outliers, correlation heatmap.
4. **Preprocessing:** encode `Extracurricular Activities` (Yes → 1, No → 0).
5. **Split:** 80/20 train/test split (`random_state=42`).
6. **Train:** `sklearn.linear_model.LinearRegression`.
7. **Evaluate** on the 2,000-row test set.

## Results

| Metric | Value |
|---|---|
| R² | 0.9890 |
| MSE | 4.08 |
| RMSE | 2.02 |
| MAE | 1.61 |

The model explains about 99% of the variance in Performance Index, and its predictions are off by roughly 1.6 points on average.

## Tech Stack

Python 3 · pandas · NumPy · Matplotlib · seaborn · scikit-learn · Jupyter / Google Colab

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/student-performance-linear-regression.git
cd student-performance-linear-regression

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset to data/Student_Performance.csv

# 5. Launch the notebook
jupyter notebook notebooks/Linear_Regression_Ass.ipynb
```

> **Note:** The notebook was written in Google Colab and reads the CSV from a Google Drive path
> (`/content/drive/MyDrive/Linear Regression/`). To run it locally, change that path to
> `../data/Student_Performance.csv` and remove the `%cd` cell.

## Project Structure

```
student-performance-linear-regression/
├── notebooks/
│   └── Linear_Regression_Ass.ipynb
├── data/
│   └── README.md          # where to get Student_Performance.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Possible Improvements

- Assign the result of `drop_duplicates()` back to `data` so the 127 duplicates are actually removed.
- Compute adjusted R² with the real sample size and feature count (n = 2000, p = 5), which gives about 0.9890.
- Add cross-validation and compare with Ridge/Lasso or tree-based models.
- Plot actual vs. predicted values and a residual plot.

## Author

**Yash Raj**: [GitHub](https://github.com/<your-username>) · [LinkedIn](https://www.linkedin.com/in/<your-handle>)
