# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 09:51:35 2026

@author: manis
"""


 # Auto Insurance Customer Segmentation – K-Means Clustering
 
 
# ------------------------------------------------------------
# STEP 1: BUSINESS UNDERSTANDING
# ------------------------------------------------------------

# 1. Business Problem Statement:
# Different customers have different insurance values,
# income levels, premium amounts and claim patterns.

# 2. Business Context:
# I want to group customers having similar insurance
# characteristics using Customer Lifetime Value,
# Income, Monthly Premium Auto and Total Claim Amount.

# 3. Problem Identification:
# - Differences in customer lifetime value
# - Variation in customer income levels
# - Differences in monthly insurance premiums
# - Variation in total claim amounts
# - Different customer insurance requirements

# 4. Business Objective:
# Maximize: Understanding of customer segments
# Minimize: Manual grouping of insurance customers
# Enable: Grouping customers with similar characteristics

# 5. Stakeholder Expectations:
# Insurance companies, marketing teams and customer
# relationship managers expect meaningful customer
# segments for better business decision-making.

# 6. Constraints and Limitations:
# - Different measurement scales
# - Sensitivity to distance calculations
# - Selection of number of clusters
# - Presence of outliers
# - Selection of relevant numerical features

# 7. Feasibility Check:
# The dataset contains numerical features suitable
# for K-Means clustering.

# 8. Success Criteria:
# - Meaningful customer groups
# - Better understanding of customer characteristics
# - Reasonable cluster separation
# - Easy business interpretation
# - Identification of high-value customer segments

# ------------------------------------------------------------
# STEP 2: DATA UNDERSTANDING
# ------------------------------------------------------------


'''
| Feature Name                  | Description                              | Type        | Relevance |
|----------------------------|------------------------------------------|-------------|-----------|
| Customer                   | Unique customer identification number   | Identifier  | Low       |
| State                      | Customer's state                         | Nominal     | Moderate  |
| Customer Lifetime Value    | Estimated value of a customer            | Continuous  | High      |
| Response                   | Customer response to insurance offer     | Binary      | Moderate  |
| Coverage                   | Insurance coverage level                 | Nominal     | High      |
| Education                  | Customer education level                 | Ordinal     | Moderate  |
| Effective To Date          | Policy effective date                    | Date        | Low       |
| EmploymentStatus           | Customer employment status               | Nominal     | Moderate  |
| Gender                     | Customer gender                          | Nominal     | Low       |
| Income                     | Annual customer income                   | Continuous  | High      |
| Location Code              | Customer location category               | Nominal     | Moderate  |
| Marital Status             | Customer marital status                  | Nominal     | Moderate  |
| Monthly Premium Auto       | Monthly auto insurance premium            | Continuous  | High      |
| Months Since Last Claim    | Months elapsed since last claim          | Discrete    | High      |
| Months Since Policy Inception | Months since policy started               | Discrete    | High      |
| Number of Open Complaints  | Number of unresolved complaints          | Discrete    | Moderate  |
| Number of Policies         | Number of policies held by customer      | Discrete    | High      |
| Policy Type                | Type of insurance policy                 | Nominal     | Moderate  |
| Policy                     | Specific insurance policy                 | Nominal     | Moderate  |
| Renew Offer Type           | Type of renewal offer                     | Nominal     | Moderate  |
| Sales Channel              | Channel used to sell insurance            | Nominal     | Moderate  |
| Total Claim Amount         | Total amount of customer claims           | Continuous  | High      |
| Vehicle Class              | Customer vehicle category                 | Nominal     | Moderate  |
| Vehicle Size               | Customer vehicle size                     | Ordinal     | Moderate  |
'''

# Key Insights:
# - 9,134 records and 24 columns.
# - Customer is a unique identifier.
# - Numerical and categorical features are present.
# - No missing values or duplicates.
# - K-Means requires numerical, standardized data.
# - Response is excluded from clustering.
# - Unsupervised learning problem.

# ------------------------------------------------------------
# STEP 3: IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------
import os
os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# ------------------------------------------------------------
# STEP 4: LOAD DATASET
# ------------------------------------------------------------

Auto = pd.read_csv("C:/My_Data_science_Project/9_K_means/AutoInsurance.csv")

# Print first five records
print("\nFirst Five Records:", Auto.head())

# Check dataset shape
print("\nDataset Shape:", Auto.shape)


# Actual Result:
# Shape = (9134, 24)
# Total records = 9134
# Total columns = 24

# ------------------------------------------------------------
# STEP 5: DATA UNDERSTANDING
# ------------------------------------------------------------

Auto.head()
Auto.info()
Auto.describe()
'''
1. Auto.head(): Displays the first five records of the dataset.
2. Auto.info(): Dataset contains 9,134 rows and 24 columns with no missing values.
3. Auto.describe(): Provides statistical summaries such as mean, standard deviation,
   minimum, maximum and quartile values for numerical features.
   '''


# ------------------------------------------------------------
# MISSING AND DUPLICATE VALUE CHECK
# ------------------------------------------------------------

print("\nMissing Values:", Auto.isnull().sum())
print("\nDuplicate Records:", Auto.duplicated().sum())


# Actual Result:
# Total customers = 9134
# Total columns = 24
# Missing values = 0
# Duplicate records = 0

# ------------------------------------------------------------
# STEP 6: BUSINESS MOMENTS DECISIONS
# ------------------------------------------------------------

Auto_num_original = Auto[["Customer Lifetime Value",
                          "Income",
                          "Monthly Premium Auto",
                          "Total Claim Amount"]]


#-----------------------------------------------------------
# First Moment - Mean
#-----------------------------------------------------------

print("\nMean:\n", Auto_num_original.mean(numeric_only=True))

'''
Mean:
Customer Lifetime Value    8004.940475
Income                    37657.380009
Monthly Premium Auto        93.219291
Total Claim Amount         434.088794
'''

# Inference:
# Customer Lifetime Value has an average of 8004.94.
# Customer Income has an average of 37657.38.
# Monthly Premium Auto has an average of 93.22.
# Total Claim Amount has an average of 434.09.
# These averages provide a baseline for understanding
# customer insurance characteristics.


#-----------------------------------------------------------
# Second Moment - Standard Deviation
#-----------------------------------------------------------

print("\nStandard Deviation:\n", Auto_num_original.std(numeric_only=True))

'''
Standard Deviation:
Customer Lifetime Value    6870.967608
Income                    30379.904734
Monthly Premium Auto        34.407967
Total Claim Amount         290.500092
'''

# Inference:
# Income has the highest numerical standard deviation
# (30379.90), indicating considerable variation in income.
# Customer Lifetime Value has a standard deviation of 6870.97,
# showing differences in customer lifetime values.
# Monthly Premium Auto has a standard deviation of 34.41.
# Total Claim Amount has a standard deviation of 290.50.

#--------------------------------------------------------------
# Third Moment - Skewness
#--------------------------------------------------------------

print("\nSkewness:\n", Auto_num_original.skew(numeric_only=True))

'''
Skewness:
Customer Lifetime Value    3.032280
Income                     0.286887
Monthly Premium Auto       2.123546
Total Claim Amount         1.714966
'''

# Inference:
# All four variables have positive skewness.
# Customer Lifetime Value has the highest skewness (3.032),
# indicating a strongly right-skewed distribution.
# Monthly Premium Auto has skewness of 2.124,
# showing considerable positive asymmetry.
# Total Claim Amount has skewness of 1.715.
# Income has the lowest skewness (0.287), indicating


#---------------------------------------------------------------------
# Fourth Moment - Kurtosis
#---------------------------------------------------------------------

print("\nKurtosis:\n", Auto_num_original.kurtosis(numeric_only=True))

'''
Kurtosis:
Customer Lifetime Value    13.823533
Income                     -1.094326
Monthly Premium Auto        6.193605
Total Claim Amount          5.979401
'''

# Inference:
# Customer Lifetime Value has high positive kurtosis (13.824),
# indicating heavy tails and potential extreme observations.
# Monthly Premium Auto has positive kurtosis (6.194),
# indicating a heavy-tailed distribution.
# Total Claim Amount has positive kurtosis (5.979),
# indicating potential extreme claim amounts.
# Income has negative kurtosis (-1.094), indicating
# a relatively flat distribution with lighter tails.

# ------------------------------------------------------------
# STEP 7: SELECT NUMERICAL FEATURES
# ------------------------------------------------------------

Auto_num = Auto[
    [
        "Customer Lifetime Value",
        "Income",
        "Monthly Premium Auto",
        "Total Claim Amount"
    ]
].copy()

# Check missing values

print("\nMissing Values:")
print(Auto_num.isnull().sum())

# Check zero income values

print("\nZero Income Records:")
print((Auto_num["Income"] == 0).sum())

# Check statistical summary

print("\nNumerical Feature Summary:")
print(Auto_num.describe())
# ------------------------------------------------------------
# STEP 8: UNIVARIATE ANALYSIS
# ------------------------------------------------------------

Auto_num.hist(
    figsize=(10, 8),
    edgecolor="black"
)

plt.suptitle("Auto Insurance Numerical Features")
plt.tight_layout()
plt.show()

'''
1. Customer Lifetime Value: Highly right-skewed; most customers have lower values.
2. Income: Values are spread across different ranges, with many zero-income records.
3. Monthly Premium Auto: Right-skewed; most customers pay lower premiums.
4. Total Claim Amount: Right-skewed; most claims are below 1,000.
'''

# ------------------------------------------------------------
# STEP 8: UNIVARIATE ANALYSIS (HISTOGRAMS)
# ------------------------------------------------------------

Auto_num.select_dtypes(include="number").hist(
    figsize=(10, 8),
    edgecolor="black"
)

plt.suptitle("Histograms of Auto Insurance Numerical Features")
plt.tight_layout()
plt.show()


# Inference:
'''
Customer Lifetime Value:
Shows the distribution of customer lifetime value.
Helps identify low-value and high-value customers.

Income:
Shows the income distribution of customers.
Helps understand the variation in customer income.

Monthly Premium Auto:
Shows the distribution of monthly insurance premiums.
Helps identify common and unusually high premium amounts.

Total Claim Amount:
Shows the distribution of insurance claim amounts.
Helps identify common claim values and extreme claims.

Overall Inference:
Histograms help understand the distribution, spread,
skewness and possible outliers in numerical features.

These insights help in understanding customer
characteristics before applying K-Means clustering.
'''
# ------------------------------------------------------------
# STEP 8: STANDARDIZATION
# ------------------------------------------------------------

# Create StandardScaler object
scaler = StandardScaler()

# Apply standardization
Auto_scaled = scaler.fit_transform(Auto_num)

# Convert array into DataFrame
Auto_scaled = pd.DataFrame(
    Auto_scaled,
    columns=Auto_num.columns,
    index=Auto_num.index
)

# Verify standardized data
print("\nStandardized Data Summary:\n", Auto_scaled.describe())
# INFERENCE:
'''
1. Count: All four numerical features contain 9,134 records.

2. Mean: Values are approximately 0, confirming successful standardization.

3. Standard Deviation: All features have a standard deviation of approximately 1.

4. Minimum and Maximum: Values show the standardized range of each feature.
   Customer Lifetime Value has the highest maximum (10.96).

5. Quartiles: The 25%, 50% and 75% values represent the
   distribution of standardized observations.

Overall: All four numerical features are successfully standardized
and ready for K-Means clustering. Extreme values are still present.
'''

# ------------------------------------------------------------
# STEP 9: ELBOW METHOD - AUTO INSURANCE DATA
# ------------------------------------------------------------

# Calculate TWSS for different values of K

TWSS = []

k_range = range(2, 8)

for k in k_range:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(Auto_scaled)

    TWSS.append(kmeans.inertia_)


# Plot Elbow Curve
plt.figure(figsize=(8, 5))

plt.plot(
    k_range,
    TWSS,
    marker="o"
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("Total Within-Cluster Sum of Squares (TWSS)")
plt.title("Elbow Method - Auto Insurance Data")
plt.xticks(list(k_range))
plt.grid(True)
plt.show()

'''
# Inference:
1. TWSS decreases as the number of clusters increases from 2 to 7.
2. A significant reduction in TWSS is observed between K=2 and K=4.
3. After K=4, the reduction in TWSS becomes comparatively smaller.
4. The graph shows a gradual elbow around K=4.
5. Therefore, K=4 is selected as a suitable candidate
   for customer segmentation.
   '''
   

# ------------------------------------------------------------
# STEP 9: BUILD FINAL K-MEANS MODEL
# ------------------------------------------------------------

# Final selection: 4 clusters
# Based on the Elbow Method graph.

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

# Train the K-Means model
model.fit(Auto_scaled)

# Assign cluster labels
Auto["clust"] = model.labels_

print("\nK-Means Model Created Successfully")


# Inference:
'''
The K-Means algorithm groups Auto Insurance customers
into four clusters based on numerical and encoded
categorical features.

The model successfully creates 4 customer segments.

Each customer is assigned to one of the four clusters:
Cluster 0, Cluster 1, Cluster 2 and Cluster 3.

The number of customers in each cluster may differ.

All customers used for model training are assigned
to one of the four clusters.

These segments help understand customer characteristics,
insurance preferences and claim patterns.
'''

# ------------------------------------------------------------
# STEP 10: CLUSTER PROFILING
# ------------------------------------------------------------

# Select cluster and numerical feature columns
Auto_new = Auto[
    [
        "clust",
        "Customer Lifetime Value",
        "Income",
        "Monthly Premium Auto",
        "Total Claim Amount"
    ]
]

# Cluster-wise Mean
print("\nCluster-wise Mean:\n")
print(Auto_new.groupby("clust").mean())

# Cluster-wise Standard Deviation
print("\nCluster-wise Standard Deviation:\n")
print(Auto_new.groupby("clust").std())

'''
Cluster 0 – Customer Segment 1:
Shows the average Customer Lifetime Value, Income,
Monthly Premium Auto and Total Claim Amount
for customers in Cluster 0.

Cluster 1 – Customer Segment 2:
Shows the average customer value, income, premium
and claim amount for customers in Cluster 1.

Cluster 2 – Customer Segment 3:
Shows the average customer value, income, premium
and claim amount for customers in Cluster 2.

Cluster 3 – Customer Segment 4:
Shows the average customer value, income, premium
and claim amount for customers in Cluster 3.

Overall Inference:
Cluster-wise mean helps compare customer characteristics
and identify differences in customer value, income,
insurance premium and claim amount across four segments.
'''

# ------------------------------------------------------------
# STEP 11: CLUSTERING PERFORMANCE METRICS
# ------------------------------------------------------------

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# Get cluster labels
labels = model.labels_

# Calculate performance metrics
silhouette = silhouette_score(Auto_scaled, labels)
db_index = davies_bouldin_score(Auto_scaled, labels)
ch_index = calinski_harabasz_score(Auto_scaled, labels)
print("\nClustering Performance Metrics")
print(f"Silhouette Score: {silhouette:.4f} "
      "(Range: -1 to +1, higher is better)"
)
print(
    f"Davies-Bouldin Index: {db_index:.4f} "
    "(Lower is better)"
)
print(
    f"Calinski-Harabasz Index: {ch_index:.4f} "
    "(Higher is better)"
)


# Inference:
'''
1. Silhouette Score:
   Measures how well customers are grouped within
   their clusters compared to other clusters.
   Higher values indicate better cluster separation.

2. Davies-Bouldin Index:
   Measures similarity between different clusters.
   Lower values indicate better cluster separation.

3. Calinski-Harabasz Index:
   Measures between-cluster separation compared
   to within-cluster variation.
   Higher values generally indicate better clustering.
'''

# ------------------------------------------------------------
# STEP 11: FINAL BUSINESS INTERPRETATION
# ------------------------------------------------------------
'''
Cluster 0 – Customer Segment 1
- Represents customers with similar insurance characteristics.
- Analyse average customer lifetime value, income,
  monthly premium and claim amount.

Cluster 1 – Customer Segment 2
- Represents another group of customers with similar
  insurance and financial characteristics.
- Compare premium and claim patterns with other clusters.

Cluster 2 – Customer Segment 3
- Represents customers with different value and
  insurance usage patterns.
- Analyse customer value and claim behaviour.

Cluster 3 – Customer Segment 4
- Represents the fourth customer group.
- Compare income, premium and claim amount to
  understand its business characteristics.

Business Value:
- Identifies different customer segments.
- Helps identify high-value and low-value customers.
- Supports targeted marketing strategies.
- Helps understand insurance premium and claim patterns.
- Supports customer retention and policy planning.
- Enables data-driven business decisions.
'''









































