# Machine-Learning-K-Means-Clustering-Projects1
1. Auto Insurance Customer Segmentation – K-Means Clustering

Unsupervised Machine Learning

1.1 Project Overview
This project focuses on segmenting auto insurance customers using the K-Means Clustering algorithm.

Insurance companies have customers with different income levels, customer lifetime values, monthly premium amounts and claim patterns.

The objective is to group customers with similar insurance and financial characteristics into different clusters. These segments can help insurance companies understand customer behaviour and support better business decisions.
1.2 Business Problem Statement
Different insurance customers have different financial conditions, insurance requirements, premium payments and claim amounts.

Identifying customer groups manually is difficult when dealing with thousands of customer records.

Therefore, K-Means Clustering is applied to identify groups of customers with similar characteristics.
1.3 Business Objectives
- Identify different customer segments based on insurance characteristics.
- Understand customer lifetime value.
- Analyse income and monthly premium patterns.
- Identify differences in customer claim amounts.
- Understand high-value and low-value customer groups.
- Support targeted marketing and customer retention strategies.
1.4 Dataset Description
Parameter	Details
Dataset name	AutoInsurance.csv
Total records	9,134
Total columns	24
Missing values	0
Duplicate records	0
Algorithm	K-Means Clustering
Selected clusters	4

The dataset contains customer demographic, insurance policy, financial and claim-related information.
1.5 Features Selected for Clustering
Feature	Description
Customer Lifetime Value	Estimated financial value of a customer
Income	Annual customer income
Monthly Premium Auto	Monthly auto insurance premium
Total Claim Amount	Total insurance claim amount

These four numerical features are selected for clustering.
1.6 Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- StandardScaler
- KMeans
1.7 Project Workflow
1. Business Understanding
2. Data Understanding
3. Import Required Libraries
4. Load Dataset
5. Data Inspection
6. Missing and Duplicate Value Analysis
7. Statistical Analysis
   - Mean
   - Standard Deviation
   - Skewness
   - Kurtosis
8. Numerical Feature Selection
9. Univariate Analysis using Histograms
10. Data Standardization using StandardScaler
11. Elbow Method
12. K-Means Model Building
13. Cluster Profiling
14. Performance Evaluation
15. Final Business Interpretation
1.8 Elbow Method
The Elbow Method is used to identify a suitable number of clusters.
- K values from 2 to 7 are evaluated.
- TWSS (Total Within-Cluster Sum of Squares) is calculated.
- The supplied analysis identifies a gradual elbow around K=4.
- Four clusters are selected for the final model.
1.9 Model Evaluation
Three clustering performance metrics are used:
Metric	Interpretation
Silhouette Score	Higher values indicate better cluster separation
Davies-Bouldin Index	Lower values indicate better clustering
Calinski-Harabasz Index	Higher values generally indicate better-defined clusters

Actual metric values should be added after running the Python script.
1.10 Cluster Profiling
Cluster profiling is performed using:
- Cluster-wise Mean
- Cluster-wise Standard Deviation
The four clusters are compared based on customer lifetime value, income, monthly premium and claim amount.

This helps identify differences in customer financial and insurance characteristics.
1.11 Business Insights and Applications
- Understand different insurance customer segments.
- Identify customers with relatively high lifetime value.
- Compare insurance premium patterns.
- Understand differences in claim amounts.
- Support targeted marketing campaigns.
- Improve customer retention planning.
- Support data-driven insurance business decisions.
1.12 Limitations
- K-Means is sensitive to outliers.
- The algorithm requires feature standardization.
- Selecting the appropriate number of clusters can be challenging.
- Results depend on the selected numerical features.
- Cluster labels require business interpretation.

2. US Crime Data Analysis – K-Means Clustering
Unsupervised Machine Learning
2.1 Project Overview
This project applies K-Means Clustering to group 50 US states based on selected crime indicators and urban population.

The objective is to identify states having similar crime indicator patterns and understand differences between the resulting clusters.

The analysis uses four numerical variables: Murder, Assault, UrbanPop and Rape.
2.2 Business Problem Statement
Different US states have different crime indicator values and urban population levels.

Understanding these variations is important for comparative analysis.

This project uses K-Means Clustering to group states with similar characteristics and explore patterns across the dataset.
2.3 Business Objectives
- Group states based on crime indicator similarities.
- Understand variations in murder indicators.
- Analyse assault and rape indicators.
- Compare urban population across clusters.
- Identify relatively higher and lower crime-indicator groups.
- Support further research and public-safety analysis.
2.4 Dataset Description
Parameter	Details
Dataset name	crime_data.csv
Total records	50
Total columns	5
Missing values	0
Duplicate records	0
Algorithm	K-Means Clustering
Selected clusters	3

The dataset contains state names and four numerical indicators.
2.5 Features Selected for Clustering
Feature	Description
Murder	Murder crime indicator
Assault	Assault crime indicator
UrbanPop	Urban population measure
Rape	Rape crime indicator

The State column is used only as an identifier and excluded from clustering.
2.6 Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- StandardScaler
- KMeans
2.7 Project Workflow
1. Business Understanding
2. Data Understanding
3. Import Required Libraries
4. Load Crime Dataset
5. Data Inspection
6. Missing and Duplicate Value Analysis
7. Statistical Analysis
   - Mean
   - Standard Deviation
   - Skewness
   - Kurtosis
8. Numerical Feature Selection
9. Histogram Analysis
10. Data Standardization
11. Elbow Method
12. K-Means Model Building
13. Cluster Distribution
14. Cluster Profiling
15. Performance Evaluation
16. Final Business Interpretation
2.8 Elbow Method
The Elbow Method is used to examine the appropriate number of clusters.
- K values from 2 to 7 are evaluated.
- TWSS is calculated for each K value.
- The supplied analysis identifies diminishing returns beyond approximately K=4.
- However, the final script selects K=3.
This difference should be explained in your GitHub documentation rather than claiming that the final K=3 was conclusively established by the elbow graph.
2.9 Model Evaluation Results
Your project records the following results:
Evaluation Metric	Result	Interpretation
Silhouette Score	0.3081	Moderate cluster separation
Davies-Bouldin Index	1.0552	Some similarity between clusters
Calinski-Harabasz Index	35.1871	Measures cluster separation relative to within-cluster variation

2.10 Cluster Profiling and Results
The final model identifies three clusters.
Cluster	States	Percentage	Description
Cluster 0	16	32%	Moderate crime indicators
Cluster 1	20	40%	Higher crime indicators
Cluster 2	14	28%	Lower crime indicators

Cluster 0 – Moderate Crime Indicators
- Average Murder: 5.656
- Average Assault: 138.875
- Average UrbanPop: 73.875
- Average Rape: 18.781
Cluster 1 – Higher Crime Indicators
- Average Murder: 12.165
- Average Assault: 255.250
- Average UrbanPop: 68.400
- Average Rape: 29.165
Cluster 2 – Lower Crime Indicators
- Average Murder: 3.971
- Average Assault: 86.500
- Average UrbanPop: 51.929
- Average Rape: 12.700
These labels describe relative averages in this dataset, not a complete assessment of crime or public safety.
2.11 Business Insights and Applications
- Compare crime indicators across states.
- Identify groups with relatively higher crime indicators.
- Understand differences in urban population.
- Support further crime pattern research.
- Help inform public-safety policy discussions.
- Enable data-driven comparative analysis.
2.12 Limitations
- Dataset contains only 50 state-level observations.
- Only four numerical features are selected.
- K-Means is sensitive to outliers and scaling.
- Cluster results depend on the selected K value.
- The analysis does not establish the causes of crime.

3. EastWest Airlines Customer Segmentation – K-Means Clustering
Unsupervised Machine Learning
3.1 Project Overview
This project focuses on customer segmentation for an airline frequent flyer programme using K-Means Clustering.

Airline customers have different frequent flyer balances, qualifying miles, bonus miles, bonus transactions and recent flight activities.

The objective is to group customers based on their frequent flyer programme characteristics and understand customer loyalty and flying behaviour.
3.2 Business Problem Statement
Airline companies need to understand their customers' travel activities, loyalty programme participation and reward preferences.

Customers may have different mileage balances, bonus transactions and flight frequencies.

Manually identifying customer groups is difficult when working with thousands of records.

K-Means Clustering is used to group customers with similar frequent flyer programme characteristics.
3.3 Business Objectives
- Identify different airline customer segments.
- Understand frequent flyer programme participation.
- Analyse customer mileage balances.
- Identify differences in bonus miles and bonus transactions.
- Understand recent flight activities.
- Compare customer loyalty and engagement patterns.
- Analyse award flight usage across customer segments.
- Support targeted loyalty offers and customer retention strategies.
3.4 Dataset Description
Parameter	Details
Dataset name	EastWestAirlines.xlsx
Total records	3,999
Total columns	12
Missing values	0 (as recorded in project analysis)
Duplicate records	0 (as recorded in project analysis)
Algorithm	K-Means Clustering
Selected clusters	4

The dataset contains frequent flyer programme information, customer balances, qualifying miles, bonus miles and flight transaction details.
3.5 Features Selected for Clustering
Your Python project selects ten numerical features.
Feature	Description
Balance	Customer's frequent flyer balance
Qual_miles	Qualifying miles earned
cc1_miles	Airline affinity credit card miles
cc2_miles	Second credit card mileage category
cc3_miles	Third credit card mileage category
Bonus_miles	Bonus miles earned
Bonus_trans	Number of bonus transactions
Flight_miles_12mo	Flight miles during the last 12 months
Flight_trans_12	Flight transactions during the last 12 months
Days_since_enroll	Number of days since programme enrolment

Excluded columns:
- ID# – Unique customer identifier.
- Award? – Reserved for business interpretation after clustering.
The Award? variable is not used to train the K-Means model. It is used to compare award-flight percentages across the resulting clusters.
3.6 Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- StandardScaler
- KMeans
3.7 Project Workflow
1. Business Understanding
2. Data Understanding
3. Import Required Libraries
4. Load Excel Dataset
5. Dataset Inspection
6. Missing and Duplicate Value Analysis
7. Statistical Analysis
   - Mean
   - Standard Deviation
   - Skewness
   - Kurtosis
8. Numerical Feature Selection
9. Univariate Analysis using Histograms
10. Data Standardization using StandardScaler
11. Elbow Method
12. K-Means Model Building
13. Cluster Distribution Analysis
14. Cluster Profiling
15. Award Flight Percentage Analysis
16. Performance Evaluation
17. Final Business Interpretation
3.8 Elbow Method
The Elbow Method is used to identify a suitable number of clusters.
- K values from 2 to 7 are evaluated.
- TWSS is calculated for each cluster count.
- The elbow curve is examined to understand the reduction in within-cluster variation.
- K=4 is selected as a candidate for the final model.
3.9 Model Development
The K-Means algorithm is configured with:
- Number of clusters: 4
- Random state: 42
- Number of initializations: 10
The model groups airline customers into four segments based on their frequent flyer programme characteristics.
3.10 Cluster Profiling
Cluster profiling is performed using:
- Cluster-wise Mean
- Cluster-wise Standard Deviation
- Cluster-wise Customer Count
The project compares the following characteristics across four clusters:
- Frequent flyer balance
- Qualifying miles
- Credit card miles
- Bonus miles
- Bonus transactions
- Recent flight miles
- Recent flight transactions
- Days since enrolment
Award Flight Distribution
The project also calculates award flight percentage by cluster.

This helps understand differences in award-flight usage across customer segments.

The Award? column is used only for post-clustering analysis.
3.11 Model Evaluation
The following three metrics are calculated:
Metric	Purpose
Silhouette Score	Measures how well customers fit within their assigned clusters
Davies-Bouldin Index	Measures similarity between clusters
Calinski-Harabasz Index	Measures separation between clusters relative to within-cluster variation

Add the actual metric values generated by your Python script to the final GitHub documentation.
3.12 Business Insights and Applications
- Identify different frequent flyer customer segments.
- Understand customer loyalty programme participation.
- Compare active and less-active customer groups.
- Analyse customer mileage accumulation.
- Understand bonus transaction behaviour.
- Compare award-flight usage.
- Develop personalized frequent flyer offers.
- Support customer retention programmes.
- Improve airline customer engagement strategies.
3.13 Limitations
- K-Means is sensitive to outliers.
- Different features have different measurement scales.
- Standardization is required before clustering.
- Selection of the number of clusters affects the results.
- The interpretation of clusters depends on the cluster-wise statistics.
- Customer segments are exploratory groups and do not predict future travel behaviour.

4. Telco Customer Segmentation – K-Means Clustering
Unsupervised Machine Learning
4.1 Project Overview
This project focuses on telecom customer segmentation using K-Means Clustering.

Telecom customers have different service usage patterns, customer tenure, monthly charges, total charges, internet usage and revenue contributions.

The objective is to group customers with similar numerical characteristics and understand their spending and usage behaviour.


4.2 Business Problem Statement
Telecommunication companies serve customers with different service preferences, billing amounts, internet usage patterns and customer relationship durations.

Understanding these differences is important for customer engagement, revenue analysis and retention planning.

K-Means Clustering is applied to identify customer groups with similar numerical characteristics.
4.3 Business Objectives
- Identify different telecom customer segments.
- Understand customer tenure patterns.
- Analyse monthly and total customer charges.
- Understand internet usage patterns.
- Identify customers with relatively high revenue contribution.
- Compare customer spending behaviour.
- Support targeted marketing strategies.
- Support customer engagement and retention planning.
4.4 Dataset Description
Parameter	Details
Dataset name	Telco_customer_churn.xlsx
Total records	7,043
Total columns	30
Missing values in Offer	3,877
Missing values in Internet Type	1,526
Duplicate records	0
Algorithm	K-Means Clustering
Selected clusters	4 candidate

The dataset contains customer information, service subscriptions, contract details, billing information, customer usage and revenue data.


4.5 Features Selected for Clustering
Your Python project selects ten numerical features.
Feature	Description
Number of Referrals	Number of referrals made by the customer
Tenure in Months	Duration of customer relationship
Avg Monthly Long Distance Charges	Average monthly long-distance charges
Avg Monthly GB Download	Average monthly internet download usage
Monthly Charge	Monthly customer billing amount
Total Charges	Total accumulated customer charges
Total Refunds	Total refunds received
Total Extra Data Charges	Additional data usage charges
Total Long Distance Charges	Total long-distance charges
Total Revenue	Total revenue generated by the customer

The following columns are excluded from clustering:
- Customer ID
- Count
- Quarter
- Categorical service-related columns
4.6 Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SimpleImputer
- StandardScaler
- KMeans
4.7 Project Workflow
1. Business Understanding
2. Data Understanding
3. Import Required Libraries
4. Load Excel Dataset
5. Dataset Inspection
6. Missing and Duplicate Value Analysis
7. Statistical Analysis
   - Mean
   - Standard Deviation
   - Skewness
   - Kurtosis
8. Numerical Feature Selection
9. Numerical Data Type Conversion
10. Univariate Analysis using Histograms
11. Missing Value Treatment using Median Imputation
12. Data Standardization using StandardScaler
13. Elbow Method
14. K-Means Model Building
15. Cluster Distribution Analysis
16. Cluster Profiling
17. Performance Evaluation
18. Final Business Interpretation
4.8 Data Preprocessing
Missing Value Treatment
The dataset contains missing values in some categorical columns.

Your current clustering script selects numerical features and handles missing values in those selected numerical features using median imputation.

The code uses:

SimpleImputer(strategy="median")

Median imputation is applied before standardization.

The categorical columns are not included in the final clustering feature matrix, so the missing categorical values are not encoded or imputed by this particular workflow.
Feature Standardization
StandardScaler is used to bring the selected numerical features onto a common scale.

This is important because the selected variables have different measurement ranges.
4.9 Elbow Method
The Elbow Method is applied to examine the appropriate number of clusters.
- K values from 2 to 7 are evaluated.
- TWSS is calculated for each K value.
- The graph does not show a clearly defined elbow point.
- K=4 and K=5 are considered potential cluster counts.
The supplied script selects K=4 for its initial final model and compares K=4 and K=5 using clustering performance metrics.

Therefore, K=4 should be described as a candidate rather than a conclusively optimal value.
4.10 Model Development
The K-Means model uses:
- Number of clusters: 4
- Random state: 42
- Number of initializations: 10
The model assigns each telecom customer to one of four clusters.

The project also calculates the number and percentage of customers in each cluster.
4.11 Cluster Profiling
Cluster profiling is performed using:
- Cluster-wise Mean
- Cluster-wise Standard Deviation
- Cluster-wise Customer Count
The following characteristics are compared across customer segments:
- Customer tenure
- Monthly charges
- Total charges
- Internet usage
- Long-distance charges
- Refunds
- Extra data charges
- Total revenue
- Number of referrals
This analysis helps understand differences in telecom customer behaviour and revenue contribution.
4.12 Model Evaluation
Your project compares two possible cluster configurations: K=4 and K=5.
Metric	Interpretation
Silhouette Score	Higher is generally better
Davies-Bouldin Index	Lower is generally better
Calinski-Harabasz Index	Higher is generally better

The actual metric values should be inserted after running the Python script.

Comparing these results helps assess the candidate cluster configurations.
4.13 Business Insights and Applications
- Identify different telecom customer groups.
- Understand customer spending patterns.
- Analyse customer tenure and revenue contribution.
- Identify differences in internet usage.
- Understand monthly billing behaviour.
- Support targeted marketing campaigns.
- Improve customer engagement strategies.
- Support further customer retention analysis.
4.14 Limitations
- The Elbow graph does not provide a clearly defined cluster count.
- K-Means is sensitive to outliers and feature selection.
- Only numerical features are included in the final clustering model.
- Categorical customer preferences are not represented in the clustering feature matrix.
- Median imputation can affect the distribution of selected features.
- The project does not predict customer churn.

5. Recommended repository presentation
Use this structure when uploading all four projects:
KMeans-Clustering-Projects/
│
├── README.md
│
├── 01_Auto_Insurance_Clustering/
│   ├── README.md
│   ├── AutoInsurance_KMean_Project.py
│   └── AutoInsurance.csv
│
├── 02_US_Crime_Clustering/
│   ├── README.md
│   ├── Crime_data_KMean_Project.py
│   └── crime_data.csv
│
├── 03_EastWest_Airlines_Clustering/
│   ├── README.md
│   ├── EastWestAirlines_KMeans_project.py
│   └── EastWestAirlines.xlsx
│
└── 04_Telco_Customer_Clustering/
    ├── README.md
    ├── Telco_customer_churn_KMean_Project.py
    └── Telco_customer_churn.xlsx


