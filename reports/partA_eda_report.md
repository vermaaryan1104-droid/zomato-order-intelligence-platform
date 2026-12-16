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

| Dimension | Defect | Affected rows/cells | Cleaning step |
|---|---|---:|---|
| Accuracy | Items equal to zero or negative | 25 rows | Removed invalid item records |
| Accuracy | Negative distances | 15 rows | Removed invalid distance records |
| Completeness | Missing cells in raw dataset, including duplicates | 1245 cells | Applied training-based imputation where required |
| Completeness | Literal NA values | 246 rows | Converted NA text to missing values |
| Consistency | Dates in DD/MM/YYYY format | 2484 rows | Parsed using explicit date formats |
| Consistency | City spelling/case differences | 1405 rows | Standardised city names |
| Consistency | Order values not convertible to numbers | 0 rows | Converted order values to numeric format |
| Timeliness | Invalid or out-of-window dates | 0 rows | Validated date range |

Note: Missing-cell counts and defect counts may overlap. Raw missing-cell counts include duplicate records.

## 4. Data Cleaning Actions

| Data Quality Issue | Cleaning Action |
|---|---|
| Duplicate orders | Removed exact duplicate records, keeping the first |
| Missing values | Imputed numeric values using training medians and weather using training mode |
| Inconsistent text | Stripped whitespace and standardised city and weather values |
| Mixed date formats | Parsed dates using explicit formats |
| Invalid distances | Removed negative distances |
| Invalid item counts | Removed zero or negative items |
| Order values | Converted INR text values into numeric format |

## 5. Conclusion

Log transformation reduced skewness in both delivery time and order value.
Distance, preparation time and rider load were the three strongest numeric
correlations with delivery time.

Correlation does not establish causation.
