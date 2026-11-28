
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Personal Expense Analysis",
    page_icon="💰",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #f3f6fc;
}

h1, h2, h3 {
    color: #172554 !important;
    font-weight: 700 !important;
}

p, label, span, div {
    color: #263449;
}

[data-testid="stSidebar"] {
    background: #172554;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #dce5f3;
    box-shadow: 0 3px 10px rgba(0,0,0,0.05);
}

.metric-label {
    color: #64748b;
    font-size: 14px;
}

.metric-value {
    color: #172554;
    font-size: 26px;
    font-weight: bold;
}

.section-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #dce5f3;
    margin-bottom: 15px;
}

.stButton button {
    background: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    df = pd.read_csv("dataset/personal_expenses.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


df = load_data()


# ---------------- SIDEBAR ----------------

st.sidebar.title("💰 Expense Analytics")

st.sidebar.write("Personal Finance Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Monthly Analysis",
        "Category Analysis",
        "Payment Analysis",
        "ML Prediction",
        "Dataset"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Personal Expense Analysis Project")


# ---------------- HELPER ----------------

def money(value):
    return f"₹{value:,.2f}"


def show_metric(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.title("💰 Personal Expense Dashboard")

    st.write(
        "Explore spending patterns, transactions, "
        "categories, and payment methods."
    )

    total_expense = df["Amount"].sum()
    average_expense = df["Amount"].mean()
    total_transactions = len(df)
    highest_expense = df["Amount"].max()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_metric(
            "Total Expenses",
            money(total_expense)
        )

    with c2:
        show_metric(
            "Average Transaction",
            money(average_expense)
        )

    with c3:
        show_metric(
            "Total Transactions",
            f"{total_transactions:,}"
        )

    with c4:
        show_metric(
            "Highest Transaction",
            money(highest_expense)
        )

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Monthly Expense Trend")

        monthly = df.groupby(
            "Month"
        )["Amount"].sum()

        fig, ax = plt.subplots()

        ax.plot(
            monthly.index,
            monthly.values,
            marker="o"
        )

        ax.set_xlabel("Month")
        ax.set_ylabel("Expenses (₹)")
        ax.set_xticks(range(1, 13))
        ax.grid(True)

        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Category-wise Expenses")

        category = df.groupby(
            "Category"
        )["Amount"].sum().sort_values()

        fig, ax = plt.subplots()

        category.plot(
            kind="barh",
            ax=ax
        )

        ax.set_xlabel("Expenses (₹)")

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Recent Transactions")

    st.dataframe(
        df.sort_values(
            "Date",
            ascending=False
        ).head(10),
        use_container_width=True
    )


# ---------------- MONTHLY ANALYSIS ----------------

elif page == "Monthly Analysis":

    st.title("📅 Monthly Expense Analysis")

    monthly = df.groupby(
        "Month"
    )["Amount"].sum()

    fig, ax = plt.subplots()

    monthly.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Total Expenses by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Expenses (₹)")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Monthly Expense Details")

    st.dataframe(
        monthly.reset_index(
            name="Total Expenses"
        ),
        use_container_width=True
    )


# ---------------- CATEGORY ANALYSIS ----------------

elif page == "Category Analysis":

    st.title("🛍️ Category-wise Expense Analysis")

    categories = df.groupby(
        "Category"
    )["Amount"].sum().sort_values(
        ascending=False
    )

    fig, ax = plt.subplots()

    categories.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Expense by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Total Amount (₹)")
    plt.xticks(rotation=35)

    st.pyplot(fig)
    plt.close(fig)

    selected = st.selectbox(
        "Select Expense Category",
        sorted(df["Category"].unique())
    )

    filtered = df[
        df["Category"] == selected
    ]

    st.metric(
        "Total Category Expenses",
        money(filtered["Amount"].sum())
    )

    st.dataframe(
        filtered,
        use_container_width=True
    )


# ---------------- PAYMENT ANALYSIS ----------------

elif page == "Payment Analysis":

    st.title("💳 Payment Method Analysis")

    payment = df.groupby(
        "Payment_Method"
    )["Amount"].sum()

    fig, ax = plt.subplots()

    payment.plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax
    )

    ax.set_ylabel("")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Payment Method Details")

    st.dataframe(
        payment.reset_index(
            name="Total Expenses"
        ),
        use_container_width=True
    )


# ---------------- ML PREDICTION ----------------

elif page == "ML Prediction":

    st.title("🤖 Machine Learning Expense Estimation")

    st.write(
        "Enter transaction details to estimate "
        "an expense amount using a trained model."
    )

    model_options = {
        "Linear Regression": "linear_regression.pkl",
        "Decision Tree": "decision_tree.pkl",
        "Random Forest": "random_forest.pkl",
        "Gradient Boosting": "gradient_boosting.pkl"
    }

    model_name = st.selectbox(
        "Select Machine Learning Model",
        list(model_options.keys())
    )

    st.subheader("Transaction Details")

    col1, col2 = st.columns(2)

    with col1:

        category = st.selectbox(
            "Expense Category",
            sorted(df["Category"].unique())
        )

        payment_method = st.selectbox(
            "Payment Method",
            sorted(df["Payment_Method"].unique())
        )

        day_of_week = st.slider(
            "Day of Week",
            0, 6, 2
        )

    with col2:

        month = st.slider(
            "Month",
            1, 12, 6
        )

        is_weekend = st.selectbox(
            "Is Weekend?",
            ["No", "Yes"]
        )

    if st.button("Estimate Expense"):

        model_path = (
            "models/" + model_options[model_name]
        )

        if os.path.exists(model_path):

            model = joblib.load(model_path)

            input_data = pd.DataFrame({
                "Category": [category],
                "Payment_Method": [payment_method],
                "Day_of_Week": [day_of_week],
                "Month": [month],
                "Is_Weekend": [
                    1 if is_weekend == "Yes" else 0
                ]
            })

            prediction = model.predict(
                input_data
            )[0]

            st.success(
                "Estimated Expense: " + money(
                    max(0, prediction)
                )
            )

        else:
            st.error(
                "Model file not found. "
                "Please run ml_model.py first."
            )

    st.markdown("---")

    st.subheader("Model Performance Comparison")

    results_path = "outputs/model_results.csv"

    if os.path.exists(results_path):

        results = pd.read_csv(results_path)

        st.dataframe(
            results,
            use_container_width=True
        )

        fig, ax = plt.subplots()

        ax.bar(
            results["Model"],
            results["MAE"]
        )

        ax.set_title("Model Comparison - MAE")
        ax.set_ylabel("Mean Absolute Error")
        plt.xticks(rotation=20)

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning(
            "Run ml_model.py to generate model results."
        )


# ---------------- DATASET ----------------

elif page == "Dataset":

    st.title("📊 Expense Dataset")

    st.write(
        "Explore all generated expense transaction records."
    )

    search_category = st.selectbox(
        "Filter by Category",
        ["All"] + sorted(df["Category"].unique())
    )

    if search_category != "All":

        display_df = df[
            df["Category"] == search_category
        ]

    else:

        display_df = df

    st.write(
        f"Showing {len(display_df)} records"
    )

    st.dataframe(
        display_df,
        use_container_width=True
    )

    csv = display_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Expense Dataset",
        csv,
        "personal_expenses.csv",
        "text/csv"
    )


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    """
    <center>
        <p>
        Personal Expense Analysis Dashboard |
        Built with Python, Pandas, Matplotlib,
        Scikit-learn and Streamlit
        </p>
    </center>
    """,
    unsafe_allow_html=True
)
