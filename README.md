
# Personal Expense Analysis Using Python

An interactive personal expense analysis dashboard built using Python, Pandas, NumPy, Matplotlib, Scikit-learn, and Streamlit.

## Project Overview

This project analyzes generated expense transaction data and provides visual insights into spending patterns.

It also uses machine learning regression models to demonstrate expense amount estimation.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

## Project Features

- Monthly expense analysis
- Category-wise expense analysis
- Payment method comparison
- Expense distribution visualization
- Weekday and weekend comparison
- Machine learning model comparison
- Interactive expense estimation
- Dataset preview and CSV download

## Machine Learning Models

Four regression models are trained:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

Evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared Score

## Project Structure

```text
Personal_Expense_Analysis/
│
├── dataset/
│   └── personal_expenses.csv
│
├── outputs/
│   ├── 01_monthly_expense_trend.png
│   ├── 02_category_expenses.png
│   ├── 03_payment_method_analysis.png
│   ├── 04_expense_distribution.png
│   ├── 05_weekday_weekend_analysis.png
│   ├── 06_monthly_category_comparison.png
│   └── model_results.csv
│
├── models/
│   ├── linear_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── gradient_boosting.pkl
│
├── generate_data.py
├── create_charts.py
├── ml_model.py
├── app.py
└── README.md
```

## Installation

Install the required libraries:

```bash
py -m pip install pandas numpy matplotlib scikit-learn streamlit joblib
```

## Run the Project

Step 1: Generate the dataset.

```bash
py generate_data.py
```

Step 2: Generate charts.

```bash
py create_charts.py
```

Step 3: Train machine learning models.

```bash
py ml_model.py
```

Step 4: Launch the dashboard.

```bash
py -m streamlit run app.py
```

## Dataset Information

The project uses 1,000 synthetically generated expense records.

The dataset includes:

- Date
- Category
- Payment Method
- Amount
- Day of Week
- Month
- Is Weekend

The dataset is generated for educational purposes and does not represent actual financial transactions.

## Disclaimer

Machine learning predictions are demonstrations using synthetic data. They should not be used for real financial planning or spending decisions.

## Author

Shanmukha Priya Bandi

B.Tech Student – School of Computing and Data Science

Sai University, Chennai
