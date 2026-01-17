1. Data
1.1 Data Description

This study uses the Adult Census Income Dataset, also known as the Census Income Dataset, a widely used benchmark dataset in the machine learning and data science community. The dataset was originally made available through the UCI Machine Learning Repository and is derived from the 1994 United States Census database.

The primary objective of the dataset is a binary classification task: to predict whether an individual’s annual income exceeds $50,000. During the 1990s, this income threshold represented a meaningful boundary for middle-class earnings in the United States. As a result, the dataset is commonly used to study how demographic, educational, and occupational factors are associated with income levels.

After data cleaning, the dataset consists of 32,536 observations with a combination of numerical and categorical features. The target variable, income, has two classes: <=50K and >50K.

Attribute Overview

The dataset includes the following key attributes:

-	Age (Continuous): Represents the age of an individual. Income generally increases with age as work experience accumulates.

-	Workclass (Categorical): Indicates the employment sector, such as private industry, government, or self-employment.

-	Fnlwgt (Final Weight): A survey weight representing how many individuals in the population are represented by a given record. This feature is typically excluded from predictive modeling but retained for completeness.

-	Education-num (Ordinal): A numerical representation of education level, where higher values correspond to higher educational attainment.

-	Marital-status and Relationship (Categorical): Describe family structure and marital situation, which are important indicators of household income dynamics.

-	Occupation (Categorical): Specifies the type of occupation, with professional and managerial roles often associated with higher income.

-	Race and Sex (Categorical): Demographic variables frequently used to analyze income inequality and potential bias.

-	Capital-gain and Capital-loss (Numerical): Represent profits or losses from asset sales. High capital gains are strong indicators of higher income.

-	Hours-per-week (Numerical): Indicates weekly working hours. The standard full-time workload is 40 hours, and deviations can significantly influence income.

-	Native-country (Categorical): Country of origin. The feature is highly imbalanced, with most individuals from the United States.

-	Income (Target Variable): Indicates whether annual income is <=50K or >50K.

D:\I5\EDA\Adult\Clean\clean-image\original_data.jpg

1.2 Data Preprocessing
To ensure data quality and reliability, a structured data preprocessing pipeline was applied. The preprocessing steps addressed missing values, duplicates, outliers, skewed distributions, and feature redundancy.
1.2.1. Handling Missing Values
An initial inspection of the dataset using standard null-value detection methods showed that no missing values were present. 

age                int64
workclass         object
fnlwgt             int64
education         object
education-num      int64
marital-status    object
occupation        object
relationship      object
race              object
sex               object
capital-gain       int64
capital-loss       int64
hours-per-week     int64
native-country    object
income            object
dtype: object

However, further examination revealed that the dataset encoded missing information using the placeholder character '?' instead of standard null values. 
To correctly identify missing data, all occurrences of '?' were first replaced with null values (NaN). After this conversion, the dataset was re-examined, and missing values were detected primarily in categorical attributes such as workclass, occupation, and native-country.

df.replace('?', np.nan, inplace=True)
df.isna().sum()

age                  0
workclass         1836
fnlwgt               0
education            0
education-num        0
marital-status       0
occupation        1843
relationship         0
race                 0
sex                  0
capital-gain         0
capital-loss         0
hours-per-week       0
native-country     582
income               0
dtype: int64

Since these missing values accounted for a relatively small proportion of the dataset and occurred in categorical variables, mode imputation was applied. Each missing entry was replaced with the most frequently occurring category within its respective column.
for col in ['workclass', 'occupation', 'native-country']:
    df[col].fillna(df[col].mode()[0], inplace=True)
df.isna().sum()

age	0
workclass	0
fnlwgt	0
education	0
education-num	0
marital-status	0
occupation	0
relationship	0
race	0
sex	0
capital-gain	0
capital-loss	0
hours-per-week	0
native-country	0
income	0

After imputation, the dataset contained no remaining missing values, ensuring completeness and consistency for subsequent analysis.
1.2.2. Duplicate Removal
The dataset was examined for duplicate records, and a small number of duplicated rows were identified. These duplicates were removed to prevent bias in statistical analysis and ensure that each observation uniquely represented an individual.
Duplicate rows: 24
df = df.drop_duplicates()
Duplicate rows: 0
1.2.3. Outlier Detection and Treatment
Outliers were examined in continuous variables, particularly age, hours-per-week, capital-gain, and capital-loss.
age: 142 outliers
hours-per-week: 9002 outliers
capital-gain: 2712 outliers
capital-loss: 1519 outliers
Outlier Analysis (IQR Method)

Column	Outliers	 Interpretation
age	142	Likely extreme ages (very young adults <17 or older >80). Usually safe to keep.
hours-per-week	9,002	Very high or very low work hours. Standard full-time is 40. High-end (80+) could indicate multiple jobs or extreme overtime. Low-end (<10) may be part-time workers. So cap is the best o
capital-gain	2,712	Many “outliers” are likely legitimate large gains (like 99,999, which is a known cap in the dataset). These are strong predictors of >50K income, so we didn’t drop.
capital-loss	1,519	Similar to capital-gain: some are extreme but meaningful. 

	Interquartile Range (IQR) – Outlier Capping
Extreme values in hours-per-week were capped using an Interquartile Range (IQR)-based approach. This method limits the influence of unrealistic working-hour values while preserving the overall structure of the data.
Formula:
"IQR"=Q_3-Q_1
"Lower Bound"=Q_1-1.5×"IQR"
"Upper Bound"=Q_3+1.5×"IQR" 
Values falling outside these bounds were considered extreme. For the hours-per-week variable, values exceeding the upper bound were capped to reduce the influence of unrealistic 

D:\I5\EDA\Adult\Clean\clean-image\Outlier Capping.png

Before capping:
count    32537.000000
mean        40.440329
std         12.346889
min          1.000000
25%         40.000000
50%         40.000000
75%         45.000000
max         99.000000
Name: hours-per-week, dtype: float64

After capping:
count    32537.000000
mean        40.393245
std         11.938373
min          8.000000
25%         40.000000
50%         40.000000
75%         45.000000
max         80.000000
Name: hours-per-week-capped, dtype: float64

	Before Capping
Min: 1 hour/week → extremely low, likely part-time or irregular work
Max: 99 hours/week → extremely high, likely multiple jobs or outlier overtime
Mean: 40.44 → close to standard full-time hours
Std: 12.35 → high variation due to extremes
	After Capping (1st & 99th Percentile)
Min capped at 8 → removed unrealistic extreme lows
Max capped at 80 → removed extreme highs
Mean: 40.39 → barely changed, main distribution preserved
Std: 11.94 → slightly reduced, less skew from extremes
25%, 50%, 75% → unchanged → majority of data unaffected
	Logarithmic Transformation (Capital-Gain & Capital-Loss)
For capital-gain and capital-loss, extreme values were not removed, as they often represent valid financial events associated with higher income levels. Instead, a logarithmic transformation was applied to these variables to reduce right skewness and stabilize their distributions, while retaining their predictive information.
Formula:
x^'=log⁡(1+x)

•  Reduced right skewness
•  Compressed extreme values
•  Better spread of non-zero observations
•  Improved interpretability

D:\I5\EDA\Adult\Clean\clean-image\cap_gain_and_loss_before.jpg
D:\I5\EDA\Adult\Clean\clean-image\cap_gain_and_loss_after.jpg

The histograms reveal that both capital-gain and capital-loss are heavily right-skewed with a large concentration of zero values and a small number of extreme observations.
+ Observations:
-	Both capital-gain and capital-loss are heavily skewed, even after log transformation. Most values are zero (or very small), which is why the bars at the left (near 0) are extremely tall.
-	Only a small number of records have large gains or losses, seen as tiny bars on the right side.

D:\I5\EDA\Adult\Clean\clean-image\boxplot_cap_gain_n_loss.jpg

-	Top-left: Capital Gain before log transform – most values near 0 with extreme outliers.
-	Top-right: Capital Gain after log transform – extreme values compressed, but zeros still dominate.
-	Bottom-left: Capital Loss before log transform – mostly zeros, some high outliers.
-	Bottom-right: Capital Loss after log transform – outliers compressed, making the plot easier to read.
You can see clearly how log transformation reduces the skew of extreme values while keeping zeros at 0.
1.2.4. Feature Redundancy Removal
The dataset contained two education-related variables: education (categorical) and education-num (ordinal). Since education-num is a direct numerical encoding of education level, the categorical education feature was removed to eliminate redundancy and simplify further analysis.

	education	education-num
224	Preschool	1
160	1st-4th	2
56	5th-6th	3
15	7th-8th	4
6	9th	5
77	10th	6
3	11th	7
415	12th	8
2	HS-grad	9
10	Some-college	10
14	Assoc-voc	11
13	Assoc-acdm	12
0	Bachelors	13
5	Masters	14
52	Prof-school	15
20	Doctorate	16
