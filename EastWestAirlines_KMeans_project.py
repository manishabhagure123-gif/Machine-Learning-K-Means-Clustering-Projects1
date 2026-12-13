# -*- coding: utf-8 -*-
"""
Created on Fri Dec 11 12:41:36 2026

@author: manis
"""

# EastWestAirlines Customer Segmentation – K-Means Clustering


# ------------------------------------------------------------
# STEP 1: BUSINESS UNDERSTANDING
# ------------------------------------------------------------

# 1. Business Problem Statement:
# Different airline customers have different frequent flyer
# balances, qualifying miles, bonus miles, flight activities
# and award flight preferences.

# 2. Business Context:
# I want to group airline customers having similar frequent
# flyer program characteristics using Balance, Qual_miles,
# Bonus_miles, Bonus_trans, Flight_miles_12mo and
# Flight_trans_12.

# 3. Problem Identification:
# - Differences in customer frequent flyer balances
# - Variation in qualifying miles earned by customers
# - Differences in bonus miles earned
# - Variation in customer bonus transactions
# - Differences in recent flight activities
# - Different customer award flight preferences

# 4. Business Objective:
# Maximize: Understanding of airline customer segments
# Minimize: Manual grouping of airline customers
# Enable: Grouping customers with similar flying behaviors

# 5. Stakeholder Expectations:
# Airline companies, marketing teams and customer
# relationship managers expect meaningful customer
# segments for better business decision-making.

# 6. Constraints and Limitations:
# - Different measurement scales
# - Sensitivity to distance calculations
# - Selection of number of clusters
# - Presence of outliers
# - Selection of relevant numerical features
# - Different customer frequent flyer activities

# 7. Feasibility Check:
# The dataset contains numerical features suitable
# for K-Means clustering.

# 8. Success Criteria:
# - Meaningful airline customer groups
# - Better understanding of customer flying behavior
# - Reasonable cluster separation
# - Easy business interpretation
# - Identification of high-value frequent flyer customers
# - Identification of active and less-active customers


# ------------------------------------------------------------
# STEP 2: DATA UNDERSTANDING
# ------------------------------------------------------------
'''
| Feature Name       | Description                              | Type        | Relevance |
|--------------------|------------------------------------------|-------------|-----------|
| ID#                | Unique customer identification number   | Identifier  | Low       |
| Balance            | Customer's frequent flyer balance        | Continuous  | High      |
| Qual_miles         | Qualifying miles earned by customer      | Continuous  | High      |
| cc1_miles          | Airline affinity credit card miles       | Ordinal     | Moderate  |
| cc2_miles          | Airline affinity credit card miles       | Ordinal     | Moderate  |
| cc3_miles          | Airline affinity credit card miles       | Ordinal     | Moderate  |
| Bonus_miles        | Bonus miles earned by customer            | Continuous  | High      |
| Bonus_trans        | Number of bonus transactions              | Discrete    | High      |
| Flight_miles_12mo  | Flight miles during last 12 months        | Continuous  | High      |
| Flight_trans_12    | Flight transactions during last 12 months | Discrete    | High      |
| Days_since_enroll  | Days since customer enrolled in program   | Discrete    | High      |
| Award?             | Whether customer received an award flight | Binary      | Moderate  |
'''

# Key Insights:

# - 3,999 records and 12 columns.
# - ID# is a unique customer identifier.
# - All 12 columns contain integer data types.
# - No missing values.
# - No duplicate records.
# - Dataset contains frequent flyer program information.
# - K-Means requires numerical, standardized data.
# - ID# is excluded from clustering.
# - Award? can be excluded from clustering and used
#   for post-clustering business interpretation.
# - Unsupervised learning problem.

# ------------------------------------------------------------
# STEP 3: IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

import os
os.environ["OMP_NUM_THREADS"] = "1"

import pandas as pd
import numpy as np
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

Airlines = pd.read_excel(
    "C:/My_Data_science_Project/9_K_means/EastWestAirlines (1).xlsx"
)

# Print first five records
print("\nFirst Five Records:\n", Airlines.head())

# Check dataset shape
print("\nDataset Shape:", Airlines.shape)

# Check column names
print("\nColumn Names:\n", Airlines.columns)

# Actual expected shape: (3999, 12)


# ------------------------------------------------------------
# STEP 5: DATA UNDERSTANDING
# ------------------------------------------------------------

# Display first five records
print("\nFirst Five Records:\n")
print(Airlines.head())

# Dataset information
print("\nDataset Information:\n")
Airlines.info()

# Statistical summary
print("\nStatistical Summary:\n")
print(Airlines.describe())

# Check data types
print("\nData Types:\n")
print(Airlines.dtypes)

# Inference:
# 1. head() displays the first five records.
# 2. info() displays rows, columns and data types.
# 3. describe() provides statistical summaries.
# 4. These functions help understand the dataset structure.


# ------------------------------------------------------------
# STEP 6: MISSING AND DUPLICATE VALUE CHECK
# ------------------------------------------------------------

# Check missing values
print("\nMissing Values:\n")
print(Airlines.isnull().sum())

# Total missing values
print("\nTotal Missing Values:",
      Airlines.isnull().sum().sum())

# Check duplicate records
print("\nDuplicate Records:",
      Airlines.duplicated().sum())

# Inference:
# Missing values and duplicate records are checked
# before performing clustering.


# ------------------------------------------------------------
# STEP 7: BUSINESS MOMENTS DECISIONS
# ------------------------------------------------------------

# Select relevant numerical features
# ID# and Award? are excluded from clustering.

Airlines_num_original = Airlines[
    [
        "Balance",
        "Qual_miles",
        "cc1_miles",
        "cc2_miles",
        "cc3_miles",
        "Bonus_miles",
        "Bonus_trans",
        "Flight_miles_12mo",
        "Flight_trans_12",
        "Days_since_enroll"
    ]
].copy()


# ------------------------------------------------------------
# FIRST MOMENT - MEAN
# ------------------------------------------------------------

print("\nMean:\n")
print(Airlines_num_original.mean())

# Inference:
# Mean represents the average value of each feature.
# It helps understand the average customer characteristics.


# ------------------------------------------------------------
# SECOND MOMENT - STANDARD DEVIATION
# ------------------------------------------------------------

print("\nStandard Deviation:\n")
print(Airlines_num_original.std())

# Inference:
# Standard deviation measures the variation in each feature.
# Higher values indicate greater variation among customers.
# Different feature scales indicate the need for standardization.


# ------------------------------------------------------------
# THIRD MOMENT - SKEWNESS
# ------------------------------------------------------------

print("\nSkewness:\n")
print(Airlines_num_original.skew())

# Inference:
# Skewness measures the asymmetry of the distribution.
# Positive skewness indicates a longer right tail.
# Negative skewness indicates a longer left tail.
# Values close to zero indicate a relatively symmetric distribution.


# ------------------------------------------------------------
# FOURTH MOMENT - KURTOSIS
# ------------------------------------------------------------

print("\nKurtosis:\n")
print(Airlines_num_original.kurtosis())

# Inference:
# Kurtosis measures the heaviness of distribution tails.
# High positive kurtosis may indicate extreme observations.
# Negative kurtosis indicates a flatter distribution.


# ------------------------------------------------------------
# STEP 8: UNIVARIATE ANALYSIS (HISTOGRAMS)
# ------------------------------------------------------------

Airlines_num_original.hist(
    figsize=(14, 10),
    edgecolor="black"
)

plt.suptitle(
    "Histograms of EastWestAirlines Numerical Features",
    fontsize=14
)

plt.tight_layout()
plt.show()

# Inference:
# Balance:
# Shows the distribution of customer frequent flyer balances.
#
# Qual_miles:
# Shows the distribution of qualifying miles.
#
# cc1_miles, cc2_miles and cc3_miles:
# Show airline credit card mileage categories.
#
# Bonus_miles:
# Shows the distribution of bonus miles earned.
#
# Bonus_trans:
# Shows the number of bonus transactions.
#
# Flight_miles_12mo:
# Shows recent customer flight miles.
#
# Flight_trans_12:
# Shows recent flight transaction frequency.
#
# Days_since_enroll:
# Shows customer enrollment duration.
#
# Overall:
# Histograms help identify distribution, skewness
# and potential outliers before applying K-Means.


# ------------------------------------------------------------
# STEP 9: STANDARDIZATION
# ------------------------------------------------------------

# Create StandardScaler object
scaler = StandardScaler()

# Apply standardization
Airlines_scaled = scaler.fit_transform(
    Airlines_num_original
)

# Convert array into DataFrame
Airlines_scaled = pd.DataFrame(
    Airlines_scaled,
    columns=Airlines_num_original.columns,
    index=Airlines_num_original.index
)

# Verify standardized data
print("\nStandardized Data Summary:\n")
print(Airlines_scaled.describe())

# Inference:
# 1. Mean values are approximately zero.
# 2. Standard deviation values are approximately one.
# 3. All ten selected features are standardized.
# 4. Standardization prevents large-scale features
#    from dominating distance calculations.
# 5. Standardization does not remove outliers.


# ------------------------------------------------------------
# STEP 10: ELBOW METHOD - EASTWESTAIRLINES DATA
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

    kmeans.fit(Airlines_scaled)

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
plt.title("Elbow Method - EastWestAirlines Data")

plt.xticks(list(k_range))
plt.grid(True)

plt.show()

# Inference:
# 1. TWSS decreases as the number of clusters increases.
# 2. Lower TWSS indicates more compact clusters.
# 3. The elbow point helps identify a suitable K value.
# 4. The final K value should also be evaluated using
#    clustering performance metrics.


# ------------------------------------------------------------
# STEP 11: BUILD FINAL K-MEANS MODEL
# ------------------------------------------------------------

# Select number of clusters based on Elbow Method.
# Here, K = 4 is selected as a candidate.

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

# Train the K-Means model
model.fit(Airlines_scaled)

# Assign cluster labels
Airlines["clust"] = model.labels_

# Display model result
print("\nK-Means Model Created Successfully")

# Check cluster assignments
print("\nCluster Labels:\n")
print(Airlines["clust"].head())

# Count customers in each cluster
print("\nCluster Distribution:\n")
print(Airlines["clust"].value_counts().sort_index())

# Inference:
# The K-Means algorithm groups customers into four clusters.
# Each customer is assigned to one cluster.
# Cluster sizes may differ based on customer characteristics.


# ------------------------------------------------------------
# STEP 12: CLUSTER PROFILING
# ------------------------------------------------------------

# Select cluster and numerical feature columns

Airlines_new = Airlines[
    [
        "clust",
        "Balance",
        "Qual_miles",
        "cc1_miles",
        "cc2_miles",
        "cc3_miles",
        "Bonus_miles",
        "Bonus_trans",
        "Flight_miles_12mo",
        "Flight_trans_12",
        "Days_since_enroll"
    ]
].copy()


# Cluster-wise Mean
print("\nCluster-wise Mean:\n")
print(
    Airlines_new.groupby("clust").mean().round(2)
)


# Cluster-wise Standard Deviation
print("\nCluster-wise Standard Deviation:\n")
print(
    Airlines_new.groupby("clust").std().round(2)
)


# Cluster-wise Customer Count
print("\nCluster-wise Customer Count:\n")
print(
    Airlines_new.groupby("clust").size()
)


# Award flight distribution by cluster
# Award? is not used to create clusters.
# It is used here only for business interpretation.

print("\nAward Flight Percentage by Cluster:\n")

award_percentage = (
    Airlines.groupby("clust")["Award?"].mean() * 100
)

print(award_percentage.round(2))


# Inference:
# Cluster-wise mean helps compare customer characteristics.
# Cluster-wise standard deviation shows variation within groups.
# Customer count shows the size of each customer segment.
# Award flight percentage helps understand award flight
# usage across the customer segments.


# ------------------------------------------------------------
# STEP 13: CLUSTERING PERFORMANCE METRICS
# ------------------------------------------------------------

# Get cluster labels
labels = model.labels_

# Calculate performance metrics

silhouette = silhouette_score(
    Airlines_scaled,
    labels
)

db_index = davies_bouldin_score(
    Airlines_scaled,
    labels
)

ch_index = calinski_harabasz_score(
    Airlines_scaled,
    labels
)


# Display performance metrics

print("\nClustering Performance Metrics")

print(
    f"\nSilhouette Score: {silhouette:.4f}"
)

print(
    f"Davies-Bouldin Index: {db_index:.4f}"
)

print(
    f"Calinski-Harabasz Index: {ch_index:.4f}"
)


# Inference:
# 1. Silhouette Score:
#    Range is -1 to +1.
#    Higher values indicate better cluster separation.
#
# 2. Davies-Bouldin Index:
#    Lower values indicate better clustering.
#
# 3. Calinski-Harabasz Index:
#    Higher values generally indicate better-defined clusters.
#
# Final model selection should consider all three metrics
# along with the business interpretation of the clusters.


# ------------------------------------------------------------
# STEP 11: FINAL BUSINESS INTERPRETATION
# ------------------------------------------------------------

'''
Cluster 0 – Customer Segment 1
- Represents customers with similar frequent flyer
  program characteristics.
- Analyse average balance, qualifying miles,
  bonus miles and recent flight activities.
- Understand customer loyalty and flying behaviour.

Cluster 1 – Customer Segment 2
- Represents another group of customers with
  different frequent flyer characteristics.
- Compare customer balance, bonus transactions
  and flight activities with other clusters.
- Identify customers with higher or lower engagement.

Cluster 2 – Customer Segment 3
- Represents customers with different loyalty
  and airline usage patterns.
- Analyse bonus miles, credit card miles and
  recent flight transactions.
- Understand customer participation in the
  frequent flyer programme.

Cluster 3 – Customer Segment 4
- Represents the fourth group of airline customers.
- Compare frequent flyer balance, qualifying miles
  and enrollment duration.
- Understand customer loyalty and programme activity.

- Identifies different airline customer segments.
- Helps identify high-value and less-active customers.
- Supports targeted marketing strategies.
- Helps understand customer loyalty and flight behaviour.
- Identifies differences in bonus miles and award flight usage.
- Supports customer retention programmes.
- Helps design personalized frequent flyer offers.
- Enables data-driven business decisions.
'''
