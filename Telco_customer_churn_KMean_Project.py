# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 11:57:53 2026

@author: manis
"""

# Telco Customer Segmentation – K-Means Clustering


# ------------------------------------------------------------
# STEP 1: BUSINESS UNDERSTANDING
# ------------------------------------------------------------

# 1. Business Problem Statement:
# Different telecom customers have different service
# preferences, monthly charges, internet usage,
# customer tenure and revenue contribution.

# 2. Business Context:
# I want to group customers having similar telecom
# characteristics using Tenure in Months,
# Monthly Charge, Total Charges, Total Revenue,
# Number of Referrals and Internet Usage.

# 3. Problem Identification:
# - Differences in customer tenure
# - Variation in monthly billing amounts
# - Differences in total customer revenue
# - Variation in internet usage patterns
# - Different customer service preferences
# - Differences in contract and payment methods

# 4. Business Objective:
# Maximize: Understanding of telecom customer segments
# Minimize: Manual grouping of telecom customers
# Enable: Grouping customers with similar characteristics

# 5. Stakeholder Expectations:
# Telecom companies, marketing teams and customer
# relationship managers expect meaningful customer
# segments for better business decision-making.

# 6. Constraints and Limitations:
# - Different measurement scales
# - Sensitivity to distance calculations
# - Selection of number of clusters
# - Presence of outliers
# - Missing values in categorical features
# - High-dimensional categorical data
# - Selection of relevant numerical features

# 7. Feasibility Check:
# The dataset contains numerical and categorical
# features suitable for customer segmentation.
# Numerical features can be standardized and
# categorical features can be encoded before
# applying K-Means clustering.

# 8. Success Criteria:
# - Meaningful customer groups
# - Better understanding of customer characteristics
# - Reasonable cluster separation
# - Easy business interpretation
# - Identification of high-revenue customer segments
# - Understanding customer service preferences

# ------------------------------------------------------------
# STEP 2: DATA UNDERSTANDING
# ------------------------------------------------------------


'''
| Feature Name                         | Description                              | Type        | Relevance |
|--------------------------------------|------------------------------------------|-------------|-----------|
| Customer ID                          | Unique customer identification number   | Identifier  | Low       |
| Count                                | Record count                             | Discrete    | Low       |
| Quarter                              | Reporting quarter                        | Nominal     | Low       |
| Referred a Friend                    | Customer referral status                 | Binary      | Moderate  |
| Number of Referrals                  | Number of referrals made                 | Discrete    | High      |
| Tenure in Months                     | Duration of customer relationship        | Continuous  | High      |
| Offer                                | Customer offer category                  | Nominal     | Moderate  |
| Phone Service                        | Phone service subscription status        | Binary      | Moderate  |
| Avg Monthly Long Distance Charges    | Average monthly long-distance charges    | Continuous  | High      |
| Multiple Lines                       | Multiple phone lines subscription        | Binary      | Moderate  |
| Internet Service                     | Internet subscription status             | Binary      | Moderate  |
| Internet Type                        | Type of internet connection              | Nominal     | Moderate  |
| Avg Monthly GB Download              | Average monthly internet usage           | Continuous  | High      |
| Online Security                      | Online security subscription status      | Binary      | Moderate  |
| Online Backup                        | Online backup subscription status        | Binary      | Moderate  |
| Device Protection Plan               | Device protection subscription status    | Binary      | Moderate  |
| Premium Tech Support                 | Premium technical support subscription  | Binary      | Moderate  |
| Streaming TV                         | Streaming TV subscription status         | Binary      | Moderate  |
| Streaming Movies                     | Streaming movies subscription status     | Binary      | Moderate  |
| Streaming Music                      | Streaming music subscription status      | Binary      | Moderate  |
| Unlimited Data                       | Unlimited data subscription status       | Binary      | Moderate  |
| Contract                             | Customer contract type                   | Nominal     | High      |
| Paperless Billing                    | Paperless billing status                 | Binary      | Moderate  |
| Payment Method                       | Customer payment method                  | Nominal     | Moderate  |
| Monthly Charge                       | Monthly customer billing amount          | Continuous  | High      |
| Total Charges                        | Total accumulated customer charges       | Continuous  | High      |
| Total Refunds                        | Total refunds received by customers      | Continuous  | Moderate  |
| Total Extra Data Charges             | Additional data usage charges            | Continuous  | Moderate  |
| Total Long Distance Charges          | Total long-distance charges              | Continuous  | High      |
| Total Revenue                         | Total revenue generated by customer      | Continuous  | High      |
'''


# Key Insights:
# - 7,043 records and 30 columns.
# - Customer ID is a unique customer identifier.
# - Numerical and categorical features are present.
# - Missing values are present in the dataset.
# - No duplicate records found.
# - K-Means requires numerical, standardized data.
# - Categorical features require encoding.
# - Customer ID, Count and Quarter are excluded
#   from customer segmentation.
# - Customer ID is used only for identification.
# - Unsupervised learning problem.
# - No Churn target column is available in this dataset.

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

Telco = pd.read_excel("C:/My_Data_science_Project/9_K_means/Telco_customer_churn.xlsx")

# Print first five records
print("\nFirst Five Records:", Telco.head())

# Check dataset shape
print("\nDataset Shape:", Telco.shape)


# Actual Result:
# Shape = (7043, 30)
# Total records = 7043
# Total columns = 30

# ------------------------------------------------------------
# STEP 5: DATA UNDERSTANDING
# ------------------------------------------------------------

# Display first five records
Telco.head()

# Check dataset information
Telco.info()

# Statistical summary of numerical features
Telco.describe()

# ------------------------------------------------------------
# INFERENCE
# ------------------------------------------------------------

# - Dataset contains 7043 records and 30 columns.
# - Numerical and categorical features are present.
# - Customer ID is an identifier.
# - Missing values are present in some columns.
# - Numerical features have different measurement scales.
# - Data cleaning, encoding and feature scaling are
#   required before applying K-Means clustering.
# - Dataset is suitable for customer segmentation.

# ------------------------------------------------------------
# MISSING AND DUPLICATE VALUE CHECK
# ------------------------------------------------------------

print("\nMissing Values:", Telco.isnull().sum())
print("\nDuplicate Records:", Telco.duplicated().sum())


# Actual Result:
# Total customers = 7043
# Total columns = 30
# Missing values = Check actual output
# Duplicate records = 0

# ------------------------------------------------------------
# MISSING AND DUPLICATE VALUE CHECK
# ------------------------------------------------------------

print("\nMissing Values:", Telco.isnull().sum())
print("\nDuplicate Records:", Telco.duplicated().sum())


# Actual Result:
# Total customers = 7043
# Total columns = 30
# Missing values = Internet Type-1526, Offer-3877
# Duplicate records = 0

# ------------------------------------------------------------
# STEP 6: BUSINESS MOMENTS DECISIONS
# ------------------------------------------------------------

Telco_num_original = Telco[[
    "Number of Referrals",
    "Tenure in Months",
    "Avg Monthly Long Distance Charges",
    "Avg Monthly GB Download",
    "Monthly Charge",
    "Total Charges",
    "Total Refunds",
    "Total Extra Data Charges",
    "Total Long Distance Charges",
    "Total Revenue"
]]


#-----------------------------------------------------------
# First Moment - Mean
#-----------------------------------------------------------

print("\nMean:\n", Telco_num_original.mean(numeric_only=True))


# Inference:
# Total Revenue has an average of 3034.38.
# Total Charges has an average of 2280.38.
# Monthly Charge has an average of 64.76.
# Customer Tenure has an average of 32.39 months.
# These averages provide a baseline for understanding
# telecom customer usage and financial characteristics.


#-----------------------------------------------------------
# Second Moment - Standard Deviation
#-----------------------------------------------------------

print("\nStandard Deviation:\n",
      Telco_num_original.std(numeric_only=True))


# Inference:
# Total Revenue has the highest standard deviation (2865.20),
# indicating considerable variation in customer revenue.
# Total Charges has a standard deviation of 2266.22,
# showing differences in accumulated customer charges.
# Tenure in Months has a standard deviation of 24.54.
# Monthly Charge has a standard deviation of 30.09.
# Customer spending and revenue vary across customers.


#--------------------------------------------------------------
# Third Moment - Skewness
#--------------------------------------------------------------

print("\nSkewness:\n",
      Telco_num_original.skew(numeric_only=True))


# Inference:
# Most numerical features have positive skewness.
# Total Refunds has the highest skewness (4.329),
# indicating a strongly right-skewed distribution.
# Total Extra Data Charges has skewness of 4.091.
# Number of Referrals has skewness of 1.446.
# Monthly Charge has negative skewness (-0.221),
# indicating a slightly left-skewed distribution.


#---------------------------------------------------------------------
# Fourth Moment - Kurtosis
#---------------------------------------------------------------------

print("\nKurtosis:\n",
      Telco_num_original.kurtosis(numeric_only=True))


# Inference:
# Total Refunds has high positive kurtosis (18.351),
# indicating heavy tails and potential extreme observations.
# Total Extra Data Charges has positive kurtosis (16.459),
# indicating potential extreme values.
# Number of Referrals has positive kurtosis (0.722).
# Tenure in Months has negative kurtosis (-1.387),
# indicating a relatively flat distribution.

# ------------------------------------------------------------
# STEP 7: SELECT AND CONVERT NUMERICAL FEATURES
# ------------------------------------------------------------

Telco_num = Telco[
    [
        "Number of Referrals",
        "Tenure in Months",
        "Avg Monthly Long Distance Charges",
        "Avg Monthly GB Download",
        "Monthly Charge",
        "Total Charges",
        "Total Refunds",
        "Total Extra Data Charges",
        "Total Long Distance Charges",
        "Total Revenue"
    ]
].copy()


# Convert selected columns into numerical data types

for col in Telco_num.columns:
    Telco_num[col] = pd.to_numeric(
        Telco_num[col], errors="coerce"
    )


# Check missing values after conversion

print("Missing values in numerical data:")
print(Telco_num.isnull().sum())

# Check selected data

print("\nSelected Numerical Features:")
print(Telco_num.head())

# Check shape

print("\nSelected Feature Shape:")
print(Telco_num.shape)
'''
# Inference:
# - Selected 10 numerical features.
# - Customer ID and categorical columns are excluded.
# - All selected features are numerical.
# - No One-Hot Encoding is required.
# - Numerical data is ready for preprocessing.
'''
# ------------------------------------------------------------
# STEP 9: UNIVARIATE ANALYSIS (HISTOGRAMS)
# ------------------------------------------------------------

Telco_num.hist(
    figsize=(14, 10),
    edgecolor="black"
)

plt.suptitle("Histograms of Telco Numerical Features")

plt.tight_layout()
plt.show()

# Inference:
'''
- Number of Referrals: Shows referral patterns.
- Tenure in Months: Shows customer relationship duration.
- Avg Monthly Long Distance Charges: Shows calling expenses.
- Avg Monthly GB Download: Shows internet usage.
- Monthly Charge: Shows monthly billing.
- Total Charges: Shows accumulated customer spending.
- Total Refunds: Shows customer refund patterns.
- Total Extra Data Charges: Shows additional data expenses.
- Total Long Distance Charges: Shows calling expenditure.
- Total Revenue: Shows customer revenue contribution.

Histograms help identify data distribution, skewness
and potential outliers before K-Means clustering.
'''
# ------------------------------------------------------------
# STEP 10: HANDLE MISSING VALUES
# ------------------------------------------------------------

# Create SimpleImputer object
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy="median")

# Apply median imputation

Telco_num_clean = imputer.fit_transform(Telco_num)

# Convert array into DataFrame

Telco_num = pd.DataFrame(
    Telco_num_clean,
    columns=Telco_num.columns,
    index=Telco_num.index
)

# Check missing values

print("\nMissing Values After Imputation:")
print(Telco_num.isnull().sum())

print(
    "\nTotal Missing Values:",
    Telco_num.isnull().sum().sum()
)

# Inference:
'''
- Missing numerical values are handled using median.
- Median imputation reduces the impact of extreme values.
- Numerical dataset is ready for standardization.
'''
# ------------------------------------------------------------
# STEP 11: STANDARDIZATION
# ------------------------------------------------------------

# Create StandardScaler object

scaler = StandardScaler()

# Apply standardization

Telco_scaled = scaler.fit_transform(Telco_num)

# Convert array into DataFrame

Telco_scaled = pd.DataFrame(
    Telco_scaled,
    columns=Telco_num.columns,
    index=Telco_num.index
)

# Verify standardized data

print("\nStandardized Data Summary:\n")
print(Telco_scaled.describe())

# Inference:
'''
- Mean values are approximately zero.
- Standard deviation is approximately one.
- All numerical features are brought to a common scale.
- Standardization prevents larger-valued features
  from dominating K-Means distance calculations.
- Data is ready for clustering.
'''

# ------------------------------------------------------------
# STEP 12: ELBOW METHOD - TELCO CUSTOMER DATA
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

    kmeans.fit(Telco_scaled)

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
plt.title("Elbow Method - Telco Customer Data")
plt.xticks(list(k_range))
plt.grid(True)
plt.show()

# Inference:
'''
The Elbow Method was applied to identify the optimal number of clusters
 for the Telco Customer Churn dataset. The TWSS value decreased as the
 number of clusters increased from 2 to 7. However, the graph did not 
 show a clearly defined elbow point. Therefore, K = 4 and K = 5 were 
 considered potential cluster values. Further evaluation using 
 Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Score
 is required to select the most suitable number of clusters.
'''
'''

The Elbow Method was used to determine the optimal
number of clusters for the Telco Customer Churn dataset.

The TWSS value decreases as the number of clusters
increases from 2 to 7.

However, the graph does not show a clearly defined
elbow point.

Therefore, K = 4 and K = 5 are considered potential
cluster values.

Further evaluation using Silhouette Score,
Davies-Bouldin Index and Calinski-Harabasz Score
is required to select the appropriate K value.
'''

# ------------------------------------------------------------
# STEP 13: BUILD FINAL K-MEANS MODEL
# ------------------------------------------------------------

# Final selection: 4 clusters
# Based on the Elbow Method graph.
# K = 4 is a candidate and should be validated using metrics.

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

# Train the K-Means model and assign cluster labels

Telco["clust"] = model.fit_predict(Telco_scaled)

print("\nK-Means Model Created Successfully")

# Cluster Distribution

print("\nCluster Distribution:")
print(Telco["clust"].value_counts().sort_index())

# Calculate cluster percentage

cluster_percentage = (
    Telco["clust"].value_counts(normalize=True).sort_index() * 100
)

print("\nCluster Percentage:")
print(cluster_percentage.round(2))

# Inference:
'''
K-Means groups telecom customers into four clusters
based on selected numerical characteristics.

Each customer is assigned to Cluster 0, 1, 2 or 3.

The cluster distribution shows how customers are
divided among the four segments.

These segments help understand customer tenure,
spending patterns, internet usage and revenue contribution.
'''

# ------------------------------------------------------------
# STEP 14: CLUSTER PROFILING
# ------------------------------------------------------------

# Select cluster and numerical feature columns

Telco_new = Telco_num.copy()

Telco_new["clust"] = model.labels_

# Cluster-wise Mean

print("\nCluster-wise Mean:\n")

print(
    Telco_new.groupby("clust").mean().round(2)
)

# Cluster-wise Standard Deviation

print("\nCluster-wise Standard Deviation:\n")

print(Telco_new.groupby("clust").std().round(2))

# Cluster-wise Customer Count

print("\nCluster-wise Customer Count:\n")

print(Telco_new.groupby("clust").size())

# Inference:
'''
Cluster 0 – Customer Segment 1:
Analyse average tenure, monthly charges and revenue.

Cluster 1 – Customer Segment 2:
Compare customer spending and internet usage.

Cluster 2 – Customer Segment 3:
Analyse customer tenure and financial contribution.

Cluster 3 – Customer Segment 4:
Compare customer referrals, charges and revenue.

Overall Inference:
Cluster profiling helps identify differences in
customer characteristics across different segments.
'''
# ------------------------------------------------------------
# STEP 15: CLUSTERING PERFORMANCE METRICS
# ------------------------------------------------------------

for k in [4, 5]:

    km = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = km.fit_predict(Telco_scaled)

    print("\nNumber of Clusters:", k)

    print("Silhouette Score:",
          silhouette_score(Telco_scaled, labels))

    print("Davies Bouldin Score:",
          davies_bouldin_score(Telco_scaled, labels))

    print("Calinski Harabasz Score:",
          calinski_harabasz_score(Telco_scaled, labels))
# ------------------------------------------------------------
# STEP 16: FINAL BUSINESS INTERPRETATION
# ------------------------------------------------------------

# Inference:
'''
Cluster 0 – Customer Segment 1:
- Represents the first group of telecom customers.
- Analyse customer tenure, monthly charges and total revenue.
- Understand their spending and usage patterns.

Cluster 1 – Customer Segment 2:
- Represents the second group of telecom customers.
- Analyse monthly charges and internet usage.
- Identify their customer spending behaviour.

Cluster 2 – Customer Segment 3:
- Represents the third group of telecom customers.
- Analyse customer tenure and revenue contribution.
- Understand their service usage patterns.

Cluster 3 – Customer Segment 4:
- Represents the fourth group of telecom customers.
- Analyse total revenue, monthly charges and referrals.
- Compare their characteristics with other customer segments.

Business Value:
- Identifies distinct customer segments based on numerical features.
- Helps understand customer spending and usage patterns.
- Supports identification of high-revenue customer groups.
- Helps develop targeted marketing strategies.
- Supports customer engagement and retention strategies.
- Enables data-driven business decisions.
'''



































