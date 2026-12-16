# Task 8 - Hypothesis Testing


Significance level: 0.05


## Test 1: Shapiro-Wilk Normality Test

H0: Delivery times follow a normal distribution.

H1: Delivery times do not follow a normal distribution.

Clear statistic: 0.965823

Clear p-value: 2.17467e-09

Clear decision: Reject H0: statistically significant result.

Rain statistic: 0.982344

Rain p-value: 9.23174e-06

Rain decision: Reject H0: statistically significant result.


## Test 2: Clear vs Rain

H0: Delivery time distributions are equal for clear and rain weather.

H1: Delivery time distributions differ between clear and rain weather.

Selected test: Mann-Whitney U test

Test statistic: 89128.500000

P-value: 3.99596e-15

Decision: Reject H0: statistically significant result.


## Test 3: Comparison Across Five Cities

Normality was checked separately for each city using a Shapiro-Wilk sample of up to 500 observations.

Bengaluru: Shapiro-Wilk statistic = 0.967306, p-value = 4.11413e-09, normality decision = Reject normality

Delhi: Shapiro-Wilk statistic = 0.972356, p-value = 4.15117e-08, normality decision = Reject normality

Hyderabad: Shapiro-Wilk statistic = 0.982734, p-value = 1.17383e-05, normality decision = Reject normality

Mumbai: Shapiro-Wilk statistic = 0.975618, p-value = 2.11193e-07, normality decision = Reject normality

Pune: Shapiro-Wilk statistic = 0.960063, p-value = 2.12222e-10, normality decision = Reject normality

H0: Delivery time distributions are equal across cities.

H1: At least one city differs.

Selected test: Kruskal-Wallis test

Test statistic: 2.993592

P-value: 0.558898

Decision: Fail to reject H0: insufficient evidence of a significant result.


## Test 4: Payment Mode and Cancellation

H0: Payment mode and cancellation are independent.

H1: Payment mode and cancellation are associated.


### Observed Frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |


### Expected Frequencies

| payment_mode   |        0 |        1 |
|:---------------|---------:|---------:|
| card           | 1810.27  | 126.731  |
| cod            | 1701.86  | 119.142  |
| upi            | 4577.54  | 320.459  |
| wallet         |  852.331 |  59.6689 |


Chi-square statistic: 182.224912

P-value: 2.91723e-39

Degrees of freedom: 3

Decision: Reject H0: statistically significant result.

Business note: A significant association does not prove that payment mode causes cancellation.


## 95% Confidence Interval

Sample size: 9568

Mean delivery time: 53.9166

95% confidence interval: (53.6249, 54.2083)

Interpretation: We are 95% confident that the population mean delivery time lies within this calculated interval.


## Type I and Type II Errors

Type I error: Rejecting H0 (normality) when the population delivery-time distribution is actually normal.

Type II error: Failing to reject H0 (normality) when the population delivery-time distribution is actually not normal.