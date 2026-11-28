
import pandas as pd
import matplotlib.pyplot as plt
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/personal_expenses.csv")

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["axes.labelsize"] = 11

# 1. Monthly Expense Trend
monthly_expenses = df.groupby(
    "Month"
)["Amount"].sum()

plt.figure()
monthly_expenses.plot(kind="line", marker="o")
plt.title("Monthly Expense Trend")
plt.xlabel("Month")
plt.ylabel("Total Expenses")
plt.xticks(range(1, 13))
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/01_monthly_expense_trend.png", dpi=300)
plt.close()

# 2. Category-wise Expenses
category_expenses = df.groupby(
    "Category"
)["Amount"].sum().sort_values(ascending=False)

plt.figure()
category_expenses.plot(kind="bar")
plt.title("Category-wise Expenses")
plt.xlabel("Expense Category")
plt.ylabel("Total Expenses")
plt.xticks(rotation=35)
plt.tight_layout()
plt.savefig("outputs/02_category_expenses.png", dpi=300)
plt.close()

# 3. Payment Method Analysis
payment_expenses = df.groupby(
    "Payment_Method"
)["Amount"].sum()

plt.figure()
payment_expenses.plot(kind="pie", autopct="%1.1f%%")
plt.title("Expenses by Payment Method")
plt.ylabel("")
plt.tight_layout()
plt.savefig("outputs/03_payment_method_analysis.png", dpi=300)
plt.close()

# 4. Daily Expense Distribution
plt.figure()
plt.hist(df["Amount"], bins=25, edgecolor="black")
plt.title("Daily Expense Amount Distribution")
plt.xlabel("Expense Amount")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig("outputs/04_expense_distribution.png", dpi=300)
plt.close()

# 5. Weekday vs Weekend Expenses
weekend_expenses = df.groupby(
    "Is_Weekend"
)["Amount"].mean()

weekend_expenses.index = [
    "Weekday" if x == 0 else "Weekend"
    for x in weekend_expenses.index
]

plt.figure()
weekend_expenses.plot(kind="bar")
plt.title("Average Weekday vs Weekend Expense")
plt.xlabel("Day Type")
plt.ylabel("Average Expense")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/05_weekday_weekend_analysis.png", dpi=300)
plt.close()

# 6. Monthly Category Comparison
monthly_category = df.pivot_table(
    index="Month",
    columns="Category",
    values="Amount",
    aggfunc="sum",
    fill_value=0
)

plt.figure()
monthly_category.plot(kind="bar", figsize=(12, 6))
plt.title("Monthly Expenses by Category")
plt.xlabel("Month")
plt.ylabel("Total Expenses")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/06_monthly_category_comparison.png", dpi=300)
plt.close()

print("ALL 6 CHARTS CREATED SUCCESSFULLY!")

print("\nSaved Charts:")
for file in sorted(os.listdir("outputs")):
    if file.endswith(".png"):
        print(file)
