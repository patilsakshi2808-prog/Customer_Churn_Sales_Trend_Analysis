# Customer Churn / Sales Trend Analysis


## Project Overview
This beginner-friendly project analyzes e-commerce transactions to understand revenue trends, product categories, customer segments, and customers who may be at risk of becoming inactive.

## Project Requirements Covered
Feature engineering and date extraction (year, month, quarter)
Customer-level metrics and customer segmentation
Pivot tables and monthly revenue trend calculations
Simple inactivity-based customer churn-risk indicator
Business recommendations summary
Visualizations using Matplotlib

## Tools and Libraries
Python
Pandas
NumPy
Matplotlib

## Project Structure
Project_03_Customer_Churn_Sales_Trend_Analysis/
├── main.py
├── requirements.txt
├── README.md
├── data/
│   └── ecommerce_sales.csv       # Generated automatically if missing
└── outputs/                      # Created automatically

## How to Run
## Google Colab
Upload main.py to Colab or paste its code into a notebook cell.
Install libraries: !pip install -r requirements.txt
Run: !python main.py

## Laptop
Install Python.
Open a terminal in the project folder.
Install libraries: pip install -r requirements.txt
Run: python main.py

## Dataset
If data/ecommerce_sales.csv is not present, the script creates a reproducible sample e-commerce dataset for practice. You can replace it with your own CSV. Required columns: Order_ID, Order_Date, Customer_ID, Product, Category, Quantity, and Unit_Price. Optional columns: Discount and Sales.

## Output Files
The outputs folder is created automatically and contains:
cleaned_sales_data.csv
customer_segments_and_churn_risk.csv
monthly_revenue_trend.csv
category_revenue_pivot.csv
customer_segment_pivot.csv
business_recommendations.txt
01_monthly_revenue_trend.png
02_revenue_by_category.png
03_customer_segments.png
04_customer_churn_risk.png

## Learning Outcome
Learn how to prepare transaction data, extract date features, summarize sales with pivot tables, segment customers, identify possible inactivity risk, and communicate findings through charts and practical recommendations.
