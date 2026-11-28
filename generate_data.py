
import pandas as pd
import numpy as np
import os

np.random.seed(42)

n = 1000

# Generate expense dates
dates = pd.date_range(
    start="2025-01-01",
    periods=365,
    freq="D"
)

expense_dates = np.random.choice(dates, n)

# Expense categories
categories = [
    "Food",
    "Shopping",
    "Transport",
    "Entertainment",
    "Healthcare",
    "Education",
    "Bills",
    "Travel"
]

# Payment methods
payment_methods = [
    "UPI",
    "Cash",
    "Credit Card",
    "Debit Card",
    "Net Banking"
]

# Generate expense data
expense_categories = np.random.choice(
    categories, n
)

payment = np.random.choice(
    payment_methods, n
)

amounts = np.random.uniform(50, 5000, n)

# Generate additional features
day_of_week = pd.to_datetime(
    expense_dates
).dayofweek

month = pd.to_datetime(
    expense_dates
).month

is_weekend = np.where(day_of_week >= 5, 1, 0)

# Create DataFrame
df = pd.DataFrame({
    "Date": expense_dates,
    "Category": expense_categories,
    "Payment_Method": payment,
    "Amount": amounts.round(2),
    "Day_of_Week": day_of_week,
    "Month": month,
    "Is_Weekend": is_weekend
})

# Sort records by date
df = df.sort_values("Date")

# Create dataset folder
os.makedirs("dataset", exist_ok=True)

# Save CSV
df.to_csv(
    "dataset/personal_expenses.csv",
    index=False
)

print("PERSONAL EXPENSE DATASET CREATED!")
print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nExpense Categories:")
print(df["Category"].value_counts())

print("\nPayment Methods:")
print(df["Payment_Method"].value_counts())

print("\nTotal Expenses:")
print(round(df["Amount"].sum(), 2))

print("\nDataset saved successfully!")
