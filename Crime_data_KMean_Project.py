
# -*- coding: utf-8 -*-
"""
STATE-WISE CRIME ANALYSIS USING K-MEANS CLUSTERING
DATASET: CRIME DATA
"""

# ------------------------------------------------------------
# STEP 1: BUSINESS UNDERSTANDING
# ------------------------------------------------------------

# 1. Business Problem Statement:
# Different states have different crime patterns
# and urban population levels.

# 2. Business Context:
# I want to group states having similar crime patterns
# using Murder, Assault, UrbanPop and Rape.

# 3. Problem Identification:
# - Different crime patterns across states
# - Variation in murder and assault indicators
# - Variation in rape indicators
# - Differences in urban population

# 4. Business Objective:
# Maximize: Understanding of state-wise crime patterns
# Minimize: Manual grouping of states
# Enable: Grouping states with similar characteristics

# 5. Stakeholder Expectations:
# Researchers and policymakers expect meaningful
# groups of states for further analysis.

# 6. Constraints and Limitations:
# - Different measurement scales
# - Sensitivity to distance calculations
# - Selection of number of clusters
# - Limited availability of crime indicators

# 7. Feasibility Check:
# The dataset contains numerical features suitable
# for K-Means clustering.

# 8. Success Criteria:
# - Meaningful groups of states
# - Better understanding of crime patterns
# - Reasonable cluster separation
# - Easy business interpretation


# ------------------------------------------------------------
# STEP 2: DATA UNDERSTANDING
# ------------------------------------------------------------

'''
| Feature Name | Description              | Type       | Relevance |
|--------------|--------------------------|------------|-----------|
| State        | Name of the state        | Identifier | Low       |
| Murder       | Murder crime indicator   | Continuous | High      |
| Assault      | Assault crime indicator  | Continuous | High      |
| UrbanPop     | Urban population measure | Continuous | Moderate  |
| Rape         | Rape crime indicator     | Continuous | High      |

Key Insights:

1. Dataset contains 50 records and 5 columns.
2. State is an identifier, excluded from clustering.
3. Four numerical features are selected.
4. Numerical features require standardization.
5. No target variable is present.
6. This is an unsupervised learning problem.
'''

# Dataset contains:
# Total records = 50 states
# Total columns = 5
# Numerical features = 4
# Text feature = State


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

Crime = pd.read_csv("C:/My_Data_science_Project/9_K_means/crime_data (1).csv")

# Rename the first column
Crime.rename(columns={"Unnamed: 0": "State"}, inplace=True)

print("\nFirst Five Records:", Crime.head())
print("\nDataset Shape:", Crime.shape)


# Actual Result:
# Shape = (50, 5)
# Total records = 50
# Total columns = 5


# ------------------------------------------------------------
# STEP 5: DATA UNDERSTANDING
# ------------------------------------------------------------
Crime.head()
Crime.info()
Crime.describe()

# Inference:
# Displays the first five records of the crime dataset.
# Displays the number of rows and columns in the dataset
# Shows column names, data types and non-null values.
# Helps understand the dataset structure, column names and sample values
# Displays statistical summaries of numerical columns.
# Shows count, mean, standard deviation, minimum, maximum and 
#quartile values.
# ------------------------------------------------------------
# MISSING AND DUPLICATE VALUE CHECK
# ------------------------------------------------------------

print("\nMissing Values:",Crime.isnull().sum())
print("\nDuplicate Records:",Crime.duplicated().sum())

# Actual Result:
# Total states = 50
# Missing values = 0
# Duplicate records = 0


# ------------------------------------------------------------
# STEP 6: BUSINESS MOMENTS DECISIONS
# ------------------------------------------------------------

Crime_num_original = Crime[["Murder", "Assault", "UrbanPop", "Rape"]]

#-----------------------------------------------------------
# First Moment - Mean
#-----------------------------------------------------------

print("\nMean:\n", Crime_num_original.mean(numeric_only=True))

'''
Mean:
Murder        7.788
Assault     170.760
UrbanPop     65.540
Rape         21.232
'''

# Inference:
# Assault has the highest average crime rate among the three crime variables.
# Urban population indicates that most states have a significant urban population.
# These averages provide a baseline for comparing crime levels across states.

#-----------------------------------------------------------
# Second Moment - Standard Deviation
#-----------------------------------------------------------
print("\nStandard Deviation:\n", Crime_num_original.std(numeric_only=True))

'''
Standard Deviation:
 Murder       4.355510
Assault     83.337661
UrbanPop    14.474763
Rape         9.366385
'''
# Inference:
# Assault has the highest numerical standard deviation (83.34), indicating 
# considerable variation in its values.
# Murder has a standard deviation of 4.36, showing variation in murder rates across states.
# Crime rates are not uniform across all states.
# Some states have considerably higher crime rates than others.

#--------------------------------------------------------------
# Third Moment - Skewness
#--------------------------------------------------------------
print("\nSkewness:\n", Crime_num_original.skew(numeric_only=True))
'''
Skewness:
 Murder      0.393956
Assault     0.234410
UrbanPop   -0.226009
Rape        0.801200
'''

# Inference:
# Murder, Assault and Rape have positive skewness, indicating right-skewed distributions.
# Rape has the highest skewness (0.801), showing the strongest positive asymmetry among the four variables.
# UrbanPop has negative skewness (-0.226), indicating slight left asymmetry.
# Overall, the distributions are not perfectly symmetrical.

#---------------------------------------------------------------------
# Fourth Moment - Kurtosis
#---------------------------------------------------------------------
print("\nKurtosis:\n", Crime_num_original.kurtosis(numeric_only=True))

'''
Kurtosis:
 Murder     -0.827488
Assault    -1.053848
UrbanPop   -0.738360
Rape        0.353964
'''
# Inference:
# Murder, Assault and UrbanPop have negative kurtosis, indicating relatively 
# flat distributions with lighter tails.
# Rape has positive kurtosis, indicating slightly heavier tails.
# Assault has the lowest kurtosis (-1.054), while Rape has the highest kurtosis (0.354).
# Rape may have more extreme observations compared with a normal distribution.


# ------------------------------------------------------------
# STEP 7: SELECT AND CONVERT NUMERICAL FEATURES
# ------------------------------------------------------------

Crime_num = Crime[["Murder", "Assault", "UrbanPop", "Rape"]].copy()

# Convert selected columns into numerical data types
#Converts invalid values into NaN - coerce
Crime_num = Crime_num.apply(pd.to_numeric, errors="coerce")


print("\nNumerical Data Types:")
print(Crime_num.dtypes)

print("\nSelected Numerical Data:")
print(Crime_num.head())

# Inference:
# Murder and Rape are stored as floating-point numbers because they contain decimal values.
# Assault and UrbanPop are stored as integers because their values are whole numbers.
# All four columns have successfully been converted into numerical data types.

# ------------------------------------------------------------
# STEP 5: UNIVARIATE ANALYSIS (HISTOGRAMS)
# ------------------------------------------------------------

Crime_num.select_dtypes(include="number").hist(
    figsize=(10, 8),
    edgecolor="black"
)

plt.suptitle("Histograms of Crime Indicators")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# STEP 7: STANDARDIZATION 
# ------------------------------------------------------------

# Create StandardScaler object
scaler = StandardScaler()

# Apply standardization
Crime_scaled = scaler.fit_transform(Crime_num)

# Convert array into DataFrame
Crime_scaled = pd.DataFrame(
    Crime_scaled,
    columns=Crime_num.columns,
    index=Crime_num.index
)

# Verify standardized data
print("\nStandardized Data Summary:\n", Crime_scaled.describe())

'''
1. Count: All four variables contain 50 observations representing 50 US states.

2. Mean: Mean values are approximately zero, indicating successful standardization.

3. Standard Deviation: All variables have a standard deviation of approximately 1, 
bringing them to a common scale.

4. Minimum and Maximum:
- Murder: -1.62 to 2.23
- Assault: -1.52 to 2.02
- UrbanPop: -2.34 to 1.78
- Rape: -1.50 to 2.67
5. Quartiles (25%, 50%, 75%): These values describe the distribution and spread of 
observations across the four variables.
'''

#--------------------------------------------------------
# STEP 8: ELBOW METHOD - US CRIME DATA
#--------------------------------------------------------

# Calculate TWSS for different values of K

TWSS = []

k_range = range(2, 8)

for k in k_range:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(Crime_scaled)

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
plt.title("Elbow Method - US Crime Data")
plt.xticks(list(k_range))
plt.grid(True)
plt.show()

'''
Inference:

The Elbow Method helps identify a suitable number of clusters
for grouping 50 US states based on Murder, Assault, UrbanPop
and Rape indicators.

As the number of clusters (K) increases, TWSS generally decreases.

Up to K=4, adding clusters significantly reduces the total within-cluster 
sum os squares(TWSS). beyond K=4, the rate of decreases flatters out
indicating diminishing returns.
'''

#------------------------------------------------------------
# STEP 9: BUILD FINAL K-MEANS MODEL
#------------------------------------------------------------

# Initial selection: 3 clusters
# Confirm this selection using the Elbow graph.

model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Train the K-Means model
model.fit(Crime_scaled)

# Assign cluster labels
Crime["clust"] = model.labels_

print("\nK-Means Model Created Successfully")

'''
Inference:
The K-Means algorithm groups 50 US states into three clusters
based on Murder, Assault, UrbanPop and Rape indicators.
The model successfully created 3 clusters.
Cluster 0: 16 states (32%).
Cluster 1: 20 states (40%).
Cluster 2: 14 states (28%).
Cluster 1 contains the highest number of states, while Cluster
2 contains the lowest.
All 50 US states have been assigned to one of the three clusters.
'''


#------------------------------------------------------------
# STEP 10: CLUSTER PROFILING
#------------------------------------------------------------

# Select cluster and crime indicator columns
Crime_new = Crime[
    ["clust", "Murder", "Assault", "UrbanPop", "Rape"]
]

# Cluster-wise Mean
print("\nCluster-wise Mean:\n")
print(Crime_new.groupby("clust").mean())

# Cluster-wise Standard Deviation
print("\nCluster-wise Standard Deviation:\n")
print(Crime_new.groupby("clust").std())
'''

- Cluster 0 – Moderate Crime Indicators (16 states, 32%): Shows moderate 
levels of Murder (5.656), Assault (138.875) and Rape (18.781), 
with the highest urban population (73.875%).

- Cluster 1 – Higher Crime Indicators (20 states, 40%):
Records the highest average Murder (12.165), Assault (255.250) 
and Rape (29.165) rates among all three clusters.

- Cluster 2 – Lower Crime Indicators (14 states, 28%): 
Shows the lowest average Murder (3.971), Assault (86.500) 
and Rape (12.700) rates.
'''


#--------------------------------------------------------
# STEP 11: CLUSTERING PERFORMANCE METRICS
#--------------------------------------------------------


labels = model.labels

silhouette = silhouette_score(Crime_scaled, labels)

db_index = davies_bouldin_score(Crime_scaled, labels)

ch_index = calinski_harabasz_score(Crime_scaled, labels)


#--------------------------------------------------------
# STEP 12: PRINT CLUSTERING PERFORMANCE METRICS
#--------------------------------------------------------

print("\nClustering Performance Metrics")

print(
    f"Silhouette Score: {silhouette:.4f} "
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
'''
1. Silhouette Score: 0.3081 – Indicates moderate cluster separation.
 States are reasonably grouped, but some overlap exists between clusters.

2. Davies-Bouldin Index: 1.0552 – Indicates some similarity between clusters, 
suggesting that cluster separation can be improved.

3. Calinski-Harabasz Index: 35.1871 – Measures the separation between 
clusters relative to variation within clusters. It is useful for comparing 
different clustering solutions.
'''

# ------------------------------------------------------------
# FINAL BUSINESS INTERPRETATION
# ------------------------------------------------------------
'''
Cluster 0 – Moderate Crime Indicator States (16 States – 32%)
- Average Murder rate: 5.656
- Average Assault rate: 138.875
- Average Urban Population: 73.875%
- Average Rape rate: 18.781
- These states show moderate crime indicators with a relatively high
 urban population.
 
Cluster 1 – Higher Crime Indicator States (20 States – 40%)
- Average Murder rate: 12.165
- Average Assault rate: 255.250
- Average Urban Population: 68.400%
- Average Rape rate: 29.165
- These states have the highest average crime indicators among all 
three clusters and may require greater attention to crime prevention.

Cluster 2 – Lower Crime Indicator States (14 States – 28%)
- Average Murder rate: 3.971
- Average Assault rate: 86.500
- Average Urban Population: 51.929%
- Average Rape rate: 12.700
- These states show comparatively lower crime indicators across all 
three crime categories.

Business Value
- Helps classify US states based on their crime patterns.
- Identifies groups of states with relatively higher crime indicators.
- Supports better planning of police resources and crime prevention activities.
- Helps policymakers develop targeted strategies for improving public safety.
- Enables data-driven comparison and decision-making. 
 
 '''
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 