
import pandas as pd
import numpy as np
from scipy import stats

# 1. Load imputed training data
df = pd.read_csv("data/train_imputed.csv")

ALPHA = 0.05
rng = np.random.default_rng(42)

print("TASK 8: HYPOTHESIS TESTING")
print("==========================")

report = []

def add(text):
    report.append(str(text))

def decision(p):
    if p < ALPHA:
        return "Reject H0: statistically significant result."
    return "Fail to reject H0: insufficient evidence of a significant result."


# ------------------------------------------------
# TEST 1: NORMALITY - SHAPIRO WILK
# ------------------------------------------------

clear = df.loc[df["weather"] == "clear", "delivery_time_min"].sample(
    n=500, random_state=42
)

rain = df.loc[df["weather"] == "rain", "delivery_time_min"].sample(
    n=500, random_state=42
)

shapiro_clear = stats.shapiro(clear)
shapiro_rain = stats.shapiro(rain)

print("\nTEST 1: SHAPIRO-WILK NORMALITY TEST")

print("H0: Delivery times follow a normal distribution.")
print("H1: Delivery times do not follow a normal distribution.")

print("Clear statistic:", shapiro_clear.statistic)
print("Clear p-value:", shapiro_clear.pvalue)
print("Clear decision:", decision(shapiro_clear.pvalue))

print("Rain statistic:", shapiro_rain.statistic)
print("Rain p-value:", shapiro_rain.pvalue)
print("Rain decision:", decision(shapiro_rain.pvalue))

add("# Task 8 - Hypothesis Testing")
add("\nSignificance level: 0.05")
add("\n## Test 1: Shapiro-Wilk Normality Test")
add("H0: Delivery times follow a normal distribution.")
add("H1: Delivery times do not follow a normal distribution.")
add(f"Clear statistic: {shapiro_clear.statistic:.6f}")
add(f"Clear p-value: {shapiro_clear.pvalue:.6g}")
add(f"Clear decision: {decision(shapiro_clear.pvalue)}")
add(f"Rain statistic: {shapiro_rain.statistic:.6f}")
add(f"Rain p-value: {shapiro_rain.pvalue:.6g}")
add(f"Rain decision: {decision(shapiro_rain.pvalue)}")


# ------------------------------------------------
# TEST 2: CLEAR VS RAIN DELIVERY TIME
# ------------------------------------------------

print("\nTEST 2: CLEAR VS RAIN")

normal_clear = shapiro_clear.pvalue >= ALPHA
normal_rain = shapiro_rain.pvalue >= ALPHA

if normal_clear and normal_rain:
    test_name = "Independent two-sample Welch t-test"
    result = stats.ttest_ind(clear, rain, equal_var=False)
else:
    test_name = "Mann-Whitney U test"
    result = stats.mannwhitneyu(
        clear, rain, alternative="two-sided"
    )

print("H0: Delivery time distributions are equal for clear and rain weather.")
print("H1: Delivery time distributions differ between clear and rain weather.")
print("Selected test:", test_name)
print("Test statistic:", result.statistic)
print("P-value:", result.pvalue)
print("Decision:", decision(result.pvalue))

add("\n## Test 2: Clear vs Rain")
add("H0: Delivery time distributions are equal for clear and rain weather.")
add("H1: Delivery time distributions differ between clear and rain weather.")
add(f"Selected test: {test_name}")
add(f"Test statistic: {result.statistic:.6f}")
add(f"P-value: {result.pvalue:.6g}")
add(f"Decision: {decision(result.pvalue)}")



# ------------------------------------------------
# TEST 3: DELIVERY TIME ACROSS FIVE CITIES
# ------------------------------------------------

print("\nTEST 3: COMPARISON ACROSS FIVE CITIES")

city_groups = []
city_normality = {}

for city_name, group in df.groupby("city"):
    city_values = group["delivery_time_min"]

    # Random sample of up to 500 observations per city
    sample = city_values.sample(
        n=min(500, len(city_values)),
        random_state=42
    )

    shapiro_result = stats.shapiro(sample)
    is_normal = shapiro_result.pvalue >= ALPHA

    city_groups.append(city_values.to_numpy())
    city_normality[city_name] = {
        "statistic": shapiro_result.statistic,
        "pvalue": shapiro_result.pvalue,
        "normal": is_normal
    }

    print(
        f"{city_name}: Shapiro p-value = "
        f"{shapiro_result.pvalue:.6g}"
    )

    print(
        "Normality decision:",
        "Fail to reject normality" if is_normal
        else "Reject normality"
    )

# Select test based on normality within each city
if all(result["normal"] for result in city_normality.values()):
    test_name_city = "One-way ANOVA"
    city_result = stats.f_oneway(*city_groups)
else:
    test_name_city = "Kruskal-Wallis test"
    city_result = stats.kruskal(*city_groups)

print("\nH0: Delivery time distributions are equal across cities.")
print("H1: At least one city differs.")
print("Selected test:", test_name_city)
print("Test statistic:", city_result.statistic)
print("P-value:", city_result.pvalue)
print("Decision:", decision(city_result.pvalue))

add("\n## Test 3: Comparison Across Five Cities")
add("Normality was checked separately for each city using a Shapiro-Wilk sample of up to 500 observations.")

for city_name, result in city_normality.items():
    add(
        f"{city_name}: Shapiro-Wilk statistic = "
        f"{result['statistic']:.6f}, "
        f"p-value = {result['pvalue']:.6g}, "
        f"normality decision = "
        f"{'Fail to reject normality' if result['normal'] else 'Reject normality'}"
    )

add("H0: Delivery time distributions are equal across cities.")
add("H1: At least one city differs.")
add(f"Selected test: {test_name_city}")
add(f"Test statistic: {city_result.statistic:.6f}")
add(f"P-value: {city_result.pvalue:.6g}")
add(f"Decision: {decision(city_result.pvalue)}")


# ------------------------------------------------
# TEST 4: PAYMENT MODE AND CANCELLATION
# ------------------------------------------------

print("\nTEST 4: PAYMENT MODE VS CANCELLATION")

observed = pd.crosstab(df["payment_mode"], df["cancelled"])

chi_result = stats.chi2_contingency(observed)

print("H0: Payment mode and cancellation are independent.")
print("H1: Payment mode and cancellation are associated.")
print("\nObserved frequencies:")
print(observed)

expected = pd.DataFrame(
    chi_result.expected_freq,
    index=observed.index,
    columns=observed.columns
)

print("\nExpected frequencies:")
print(expected)

print("\nChi-square statistic:", chi_result.statistic)
print("P-value:", chi_result.pvalue)
print("Degrees of freedom:", chi_result.dof)
print("Decision:", decision(chi_result.pvalue))

add("\n## Test 4: Payment Mode and Cancellation")
add("H0: Payment mode and cancellation are independent.")
add("H1: Payment mode and cancellation are associated.")
add("\n### Observed Frequencies")
add(observed.to_markdown())
add("\n### Expected Frequencies")
add(expected.to_markdown())
add(f"\nChi-square statistic: {chi_result.statistic:.6f}")
add(f"P-value: {chi_result.pvalue:.6g}")
add(f"Degrees of freedom: {chi_result.dof}")
add(f"Decision: {decision(chi_result.pvalue)}")
add(
    "Business note: A significant association does not prove "
    "that payment mode causes cancellation."
)


# ------------------------------------------------
# 95% CONFIDENCE INTERVAL
# ------------------------------------------------

print("\n95% CONFIDENCE INTERVAL")

values = df["delivery_time_min"].dropna()

mean_value = values.mean()
std_value = values.std(ddof=1)
n = len(values)

margin = 1.96 * std_value / np.sqrt(n)

lower = mean_value - margin
upper = mean_value + margin

print("Mean:", mean_value)
print("95% confidence interval:", lower, "to", upper)

add("\n## 95% Confidence Interval")
add(f"Sample size: {n}")
add(f"Mean delivery time: {mean_value:.4f}")
add(f"95% confidence interval: ({lower:.4f}, {upper:.4f})")
add(
    "Interpretation: We are 95% confident that the population "
    "mean delivery time lies within this calculated interval."
)


# ------------------------------------------------
# TYPE I AND TYPE II ERRORS
# ------------------------------------------------

print("\nTYPE I ERROR:")
print(
    "Concluding delivery times are not normally distributed "
    "when they actually are."
)

print("\nTYPE II ERROR:")
print(
    "Concluding there is insufficient evidence against normality "
    "when the delivery times are actually not normally distributed."
)

add("\n## Type I and Type II Errors")
add(
    "Type I error: Rejecting H0 (normality) when the population "
    "delivery-time distribution is actually normal."
)
add(
    "Type II error: Failing to reject H0 (normality) when the "
    "population delivery-time distribution is actually not normal."
)


# ------------------------------------------------
# SAVE REPORT
# ------------------------------------------------

with open(
    "reports/partA_hypothesis_testing.md",
    "w",
    encoding="utf-8"
) as file:
    file.write("\n\n".join(report))

print("\nReport saved: reports/partA_hypothesis_testing.md")
print("\nTASK 8 COMPLETED!")
