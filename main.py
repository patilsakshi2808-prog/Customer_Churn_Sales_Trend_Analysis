from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DATA_FILE = DATA_DIR / "ecommerce_sales.csv"
OUTPUT_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

def create_sample_data(path: Path, rows: int = 1200) -> pd.DataFrame:
    """Create clearly labeled sample e-commerce transactions for practice."""
    rng = np.random.default_rng(42)
    customers = [f"CUST{i:04d}" for i in range(1, 181)]
    products = ["Laptop", "Phone", "Headphones", "Shoes", "Watch", "Backpack", "Tablet"]
    categories = {
        "Laptop": "Electronics", "Phone": "Electronics", "Headphones": "Electronics",
        "Tablet": "Electronics", "Shoes": "Fashion", "Watch": "Accessories",
        "Backpack": "Accessories"
    }
    prices = {"Laptop": 55000, "Phone": 22000, "Headphones": 2500, "Shoes": 3000,
              "Watch": 4500, "Backpack": 1800, "Tablet": 18000}
    product = rng.choice(products, rows)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, rows), unit="D")
    qty = rng.integers(1, 4, rows)
    unit_price = np.array([prices[p] for p in product]) * rng.uniform(0.85, 1.15, rows)
    discount = rng.choice([0, 0.05, 0.10, 0.15], rows, p=[0.45, 0.25, 0.20, 0.10])
    df = pd.DataFrame({
        "Order_ID": [f"ORD{i:05d}" for i in range(1, rows + 1)],
        "Order_Date": dates,
        "Customer_ID": rng.choice(customers, rows),
        "Product": product,
        "Category": [categories[p] for p in product],
        "Quantity": qty,
        "Unit_Price": unit_price.round(2),
        "Discount": discount
    })
    df["Sales"] = (df["Quantity"] * df["Unit_Price"] * (1 - df["Discount"])).round(2)
    df.to_csv(path, index=False)
    print(f"Sample dataset created: {path}")
    return df

def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        df = create_sample_data(DATA_FILE)
    else:
        df = pd.read_csv(DATA_FILE)
    required = {"Order_ID", "Order_Date", "Customer_ID", "Product", "Category",
                "Quantity", "Unit_Price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    df = df.dropna(subset=["Order_Date", "Customer_ID", "Quantity", "Unit_Price"]).copy()
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Unit_Price"] = pd.to_numeric(df["Unit_Price"], errors="coerce")
    df = df.dropna(subset=["Quantity", "Unit_Price"])
    if "Discount" not in df.columns:
        df["Discount"] = 0
    df["Discount"] = pd.to_numeric(df["Discount"], errors="coerce").fillna(0).clip(0, 1)
    if "Sales" not in df.columns:
        df["Sales"] = df["Quantity"] * df["Unit_Price"] * (1 - df["Discount"])
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    df = df.dropna(subset=["Sales"])
    df = df.drop_duplicates(subset=["Order_ID"])
    return df

def main():
    print("=" * 60)
    print("CUSTOMER CHURN / SALES TREND ANALYSIS")
    print("=" * 60)
    df = load_data()

    # Feature engineering: extract useful date features.
    df["Year"] = df["Order_Date"].dt.year
    df["Month"] = df["Order_Date"].dt.month
    df["Month_Name"] = df["Order_Date"].dt.strftime("%b")
    df["Quarter"] = df["Order_Date"].dt.to_period("Q").astype(str)

    # Customer-level metrics and a simple inactivity-based churn-risk indicator.
    reference_date = df["Order_Date"].max() + pd.Timedelta(days=1)
    customer = df.groupby("Customer_ID").agg(
        Total_Orders=("Order_ID", "nunique"),
        Total_Revenue=("Sales", "sum"),
        Last_Order_Date=("Order_Date", "max")
    ).reset_index()
    customer["Days_Since_Last_Order"] = (reference_date - customer["Last_Order_Date"]).dt.days
    customer["Customer_Segment"] = pd.cut(
        customer["Total_Revenue"],
        bins=[-0.01, 5000, 20000, float("inf")],
        labels=["Low Value", "Medium Value", "High Value"]
    ).astype(str)
    customer["Churn_Risk"] = np.where(customer["Days_Since_Last_Order"] > 90, "At Risk", "Active")

    # Pivot tables and trends.
    monthly = df.groupby(df["Order_Date"].dt.to_period("M"))["Sales"].sum().reset_index()
    monthly["Order_Date"] = monthly["Order_Date"].astype(str)
    monthly = monthly.rename(columns={"Sales": "Monthly_Revenue"})
    category_pivot = pd.pivot_table(
        df, values="Sales", index="Category", columns="Year",
        aggfunc="sum", fill_value=0
    )
    segment_pivot = pd.pivot_table(
        customer, values="Total_Revenue", index="Customer_Segment",
        columns="Churn_Risk", aggfunc="count", fill_value=0
    )

    # Save analysis outputs.
    df.to_csv(OUTPUT_DIR / "cleaned_sales_data.csv", index=False)
    customer.to_csv(OUTPUT_DIR / "customer_segments_and_churn_risk.csv", index=False)
    monthly.to_csv(OUTPUT_DIR / "monthly_revenue_trend.csv", index=False)
    category_pivot.to_csv(OUTPUT_DIR / "category_revenue_pivot.csv")
    segment_pivot.to_csv(OUTPUT_DIR / "customer_segment_pivot.csv")

    # Charts.
    plt.figure(figsize=(10, 5))
    plt.plot(monthly["Order_Date"], monthly["Monthly_Revenue"], marker="o")
    plt.title("Monthly Revenue Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_monthly_revenue_trend.png", dpi=150)
    plt.close()

    category_sales = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    category_sales.plot(kind="bar")
    plt.title("Revenue by Product Category")
    plt.xlabel("Category")
    plt.ylabel("Revenue")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_revenue_by_category.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    customer["Customer_Segment"].value_counts().reindex(
        ["Low Value", "Medium Value", "High Value"]
    ).plot(kind="bar")
    plt.title("Customer Segments")
    plt.xlabel("Customer Segment")
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_customer_segments.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    customer["Churn_Risk"].value_counts().plot(kind="pie", autopct="%1.1f%%")
    plt.title("Customer Activity Status (90-day inactivity rule)")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_customer_churn_risk.png", dpi=150)
    plt.close()

    total_revenue = df["Sales"].sum()
    total_orders = df["Order_ID"].nunique()
    total_customers = df["Customer_ID"].nunique()
    at_risk = int((customer["Churn_Risk"] == "At Risk").sum())
    top_category = category_sales.index[0] if len(category_sales) else "N/A"
    best_month = monthly.loc[monthly["Monthly_Revenue"].idxmax(), "Order_Date"] if len(monthly) else "N/A"

    recommendations = [
        f"Top revenue category: {top_category}. Consider maintaining stock and promoting related products.",
        f"Highest-revenue month in this dataset: {best_month}. Review campaigns and seasonality for this period.",
        f"{at_risk} customers are marked At Risk because they have had no order in more than 90 days. Consider a win-back campaign.",
        "Use the customer segment file to create targeted offers for high-, medium-, and low-value customers."
    ]
    with open(OUTPUT_DIR / "business_recommendations.txt", "w", encoding="utf-8") as f:
        f.write("BUSINESS RECOMMENDATIONS\n\n")
        for i, item in enumerate(recommendations, 1):
            f.write(f"{i}. {item}\n")

    print("\nPROJECT SUMMARY")
    print(f"Total revenue: Rs. {total_revenue:,.2f}")
    print(f"Total orders: {total_orders}")
    print(f"Unique customers: {total_customers}")
    print(f"Customers at risk: {at_risk}")
    print(f"Top category: {top_category}")
    print("\nAll tables, recommendations, and charts saved in the outputs folder.")
    print("Note: 'At Risk' is a simple practice rule based on >90 days without an order; it is not a validated churn model.")

if __name__ == "__main__":
    main()