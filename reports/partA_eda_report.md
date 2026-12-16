# Task 7 - Exploratory Data Analysis

## 1. Skewness Analysis

| Feature | Before Log | After Log |
|---|---:|---:|
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |

## 2. Three Features Most Correlated with Delivery Time

| Feature | Correlation Coefficient |
|---|---:|
| distance_km | 0.797466 |
| prep_time_min | 0.375893 |
| rider_load | 0.193909 |

## 3. Data Quality Table

| Dimension | Check | Finding |
|---|---|---|
| Accuracy | Items equal to zero or negative | 25 rows |
| Accuracy | Negative distances | 15 rows |
| Completeness | Missing cells in raw dataset (including duplicates) | 1491 |
| Completeness | Text NA values | 0 |
| Consistency | Dates in DD/MM/YYYY format | 2484 rows |
| Consistency | City spelling/case differences | 1405 rows |
| Consistency | Order values not convertible to numbers | 0 rows |
| Timeliness | Dates outside expected window or invalid | 0 rows |

## 4. Data Cleaning Actions and Their Impact

| Data Quality Issue | Cleaning Action |
|---|---|
| Duplicate orders | Removed duplicate records |
| Missing values | Used training medians and modes for imputation |
| Inconsistent text | Standardised text values |
| Mixed date formats | Converted dates using explicit formats |
| Invalid distances | Removed negative distances |
| Invalid item counts | Removed zero or negative items |
| Invalid order values | Converted values into numeric format |
