# Zomato Order Intelligence Platform

Zomato Order Intelligence Platform – Machine Learning Capstone Project.

## Project Overview

This project analyzes Zomato order data through data cleaning, statistical analysis, exploratory data analysis, and machine learning preparation.

## Data Dictionary – orders.csv

| Column | Description |
|---|---|
| order_id | Unique order identifier |
| customer_id | Unique customer identifier |
| restaurant_id | Unique restaurant identifier |
| order_ts | Date and time when the order was placed |
| city | City where the order was placed |
| items | Number of items in the order |
| order_value_inr | Order value in Indian Rupees |
| distance_km | Delivery distance in kilometres |
| prep_time_min | Restaurant preparation time in minutes |
| rider_load | Rider workload |
| weather | Weather condition during delivery |
| payment_mode | Payment method used for the order |
| promo_used | Indicates whether a promotional offer was used |
| delivery_time_min | Delivery time in minutes |
| cancelled | Indicates whether the order was cancelled |
| refund_issued | Indicates whether a refund was issued |

## Other Project Files

- `data/generate_data.py` – Generates the project datasets.
- `data/customers.csv` – Customer information.
- `data/restaurants.csv` – Restaurant information.
- `data/orders.csv` – Raw order dataset.
- `data/anomaly_truth.csv` – Anomaly reference data.
- `data/interactions.csv` – User interaction data.
- `data/tickets.csv` – Customer support ticket data.
- `data/golden_set.json` – Golden evaluation dataset.
- `data/help_center.json` – Help centre information.
- `src/cleaning.py` – Data cleaning functions.
- `scripts/` – Part A analysis and processing scripts.
- `reports/` – Generated analysis reports.
- `models/` – Model-related project files.
- `tests/` – Project tests.

## Part A Outputs

- Cleaned order dataset
- Training and testing datasets
- Imputed datasets
- Data cleaning audit
- Statistical analysis
- Exploratory data analysis
- Hypothesis testing
- NumPy and Pandas comparison

## Technologies Used

Python, Pandas, NumPy, SciPy, Matplotlib, Seaborn and Scikit-learn.
