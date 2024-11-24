# Table of Contents

- [Project Overview](#project-overview)
- [Data Processing](#data-processing)
  - [Fraud Detection Algorithm](#fraud-detection-algorithm)
  - [Correct Month Extraction](#correct-month-extraction)
- [Exploration and Insights Generation](#exploration-and-insights-generation)
  - [Count of Goods and Services](#count-of-goods-and-services)
  - [Count of Goods by State](#count-of-goods-by-state)
  - [Count and Percentage of States with the Most Canceled, Finished, and Active Transactions from the Kind Goods](#count-and-percentage-of-states-with-the-most-canceled-finished-and-active-transactions-from-the-kind-goods)
  - [Count of Services by State](#count-of-services-by-state)
  - [Count and Percentage of States with the Most Canceled, Finished, and Active Transactions from the Kind Services](#count-and-percentage-of-states-with-the-most-canceled-finished-and-active-transactions-from-the-kind-services)
- [Insights Generated Through Exploratory Data Analysi](#insights-generated-through-exploratory-data-analysis)
  - [Monthly Transaction Patterns](#monthly-transaction-patterns)
  - [Dynamics Of Goods vs Services](#dynamics-of-goods-vs-services)
  - [Geographic Distribution Of Goods](#geographic-distribution-of-goods)
  - [Opportunities For Business Strategy Adjustments](#opportunities-for-business-strategy-adjustments)
- [Algorithm for Predicting Scores](#Algorithm-for-Predicting-Scores)
  - [Data Analysis](#Data-Analysis)
  - [Data Processing score](#Data-Processing-score)
  - [Duplicate Classification Algorithm](#Duplicate-Classification-Algorithm)
  - [Score Calculation](#Score-Calculation)
  - [Score with Categorized Total Monetary Value](#Score-with-Categorized-Total-Monetary-Value)
  - [Regression Model with Categorized Monetary Value Score](#Regression-Model-with-Categorized-Monetary-Value-Score)
    - [Conclusion Categorized Monetary Value Score](#Conclusion-Categorized-Monetary-Value-Score)
  - [Score with Normalized Total Monetary Value](#Score-with-Normalized-Total-Monetary-Value)
    - [Conclusion Normalized Total Monetary Value](#Conclusion-Normalized-Total-Monetary-Value)
  - [Score with Log-Scaled Total Monetary Value](#Score-with-Log-Scaled-Total-Monetary-Value)
    - [Changes to the Log-Scaled Monetary Value Model](#Changes-to-the-Log-Scaled-Monetary-Value-Model) 
    - [Conclusion Log-Scaled Total Monetary Value](#Conclusion-Log-Scaled-Total-Monetary-Value) 
  - [Random Forest Predictive Model](#Random-Forest-Predictive-Model) 
    - [Conclusion Random Forest Predictive Model](#Conclusion-Random-Forest-Predictive-Model)
- [Duplicate Forecast Algorithm](#Duplicate-Forecast-Algorithm)
  - [Duplicate Analysis](#Duplicate-Analysis)
  - [Duplicate Data Processing](#Duplicate-Data-Processing)
  - [Duplicate Total Forecast Algorithm](#Duplicate-Total-Forecast-Algorithm)
  - [Forecast with New ARIMA Value](#Forecast-with-New-ARIMA-Value)
  - [Conclusion Previson](#Conclusion-Previson)
- [Development of Payment Clustering by State with K-Means](#development-of-payment-clustering-by-state-with-k-means)
  - [Objective](#objective)
  - [Functionality](#functionality)
- [Benefits of Choosing K-Means](#benefits-of-choosing-k-means)
  - [1. Simplicity and Efficiency](#1-simplicity-and-efficiency)
  - [2. Scalability](#2-scalability)
  - [3. Identification of Geographic and Operational Patterns](#3-identification-of-geographic-and-operational-patterns)
  - [4. Easy Interpretation and Visualization](#4-easy-interpretation-and-visualization)
  - [5. Flexibility in Defining the Number of Clusters](#5-flexibility-in-defining-the-number-of-clusters)
  - [6. Fast Computation](#6-fast-computation)
- [Implementation of State Grouping with K-Means](#implementation-of-state-grouping-with-k-means)
  - [Introduction](#introduction)
  - [Code Details](#code-details)
    - [1. Importing Libraries](#1-importing-libraries)
    - [2. Loading the Data](#2-loading-the-data)
    - [3. Handling Null Values](#3-handling-null-values)
    - [4. Normalizing Variables](#4-normalizing-variables)
    - [5. Determining the Optimal Number of Clusters](#5-determining-the-optimal-number-of-clusters)
    - [6. Applying K-Means](#6-applying-k-means)
    - [7. Saving and Visualizing Grouped Data](#7-saving-and-visualizing-grouped-data)
    - [8. Logarithmic Transformation of Duplicates](#8-logarithmic-transformation-of-duplicates)
    - [9. Creation of Interactive Map](#9-creation-of-interactive-map)
    - [10. 3D Chart](#10-3d-chart)
  - [Insights Generated](#insights-generated)
    - [Geographical Distribution of Toll Payment Stations](#1-geographical-distribution-of-toll-payment-stations)
    - [Correlation with Transaction Volume](#2-correlation-with-transaction-volume)
    - [Regional Operational Efficiency](#3-regional-operational-efficiency)
    - [Analysis of Expansion or Reduction Trends](#4*analysis-of-expansion-or-reduction-trends)
    - [Market Segmentation for Strategies](#5-market-segmentation-for-strategies)
- [Analysis of possible fraud through the historical average of previous values.](#analysis-of-possible-fraud-through-historical-average-of-previous-values)
***


# Project Overview

This semester's challenge involves working with a provided dataset, focusing on transforming raw data into useful information and valuable insights for machine learning training.


## Data Processing

The first step of the project was to perform data preprocessing. This included tasks such as cleaning inconsistent values, filling in missing data, and normalizing formats. Proper data processing was crucial to ensure that subsequent analyses were accurate and reliable.

At the beginning of the analysis, it was identified that there was a column named `payment_place` in the `.csv` file `asset_trade_bills`, which is meant to show the location of transactions. This column contained various data, such as addresses, cities, or states. To improve understanding, we decided to preprocess this column, standardizing it to show only the state information.

As a result of this preprocessing, it was identified that each participant could have transactions in different states.

| participant_id                          | AL | AM | BA | CE | ES | GO | MA | MG | PA |
|-----------------------------------------|----|----|----|----|----|----|----|----|----|
| 1                                       | 0  | 7  | 5  | 0  | 7  | 0  | 0  | 23 | 0  |
| 31                                      | 0  | 1  | 4  | 0  | 0  | 0  | 0  | 2  | 0  |
| 3                                       | 0  | 0  | 0  | 0  | 0  | 0  | 0  | 20 | 0  |
| 70                                      | 0  | 0  | 2  | 0  | 0  | 18 | 0  | 602| 0  |
| 97                                      | 32 | 0  | 137| 7  | 13 | 0  | 0  | 1  | 0  |
| 2                                       | 0  | 0  | 101| 0  | 0  | 0  | 0  | 0  | 0  |
| 4                                       | 6  | 1  | 242| 222| 0  | 0  | 0  | 0  | 3  |
| 5                                       | 0  | 0  | 0  | 0  | 0  | 0  | 0  | 5  | 0  |
| 9                                       | 0  | 0  | 74 | 533| 0  | 0  | 0  | 21 | 0  |

### Fraud Detection Algorithm

With this analysis, we developed an algorithm that checks for the frequent state, which represents the standard state for each participant. Using the coordinates of that state, we analyze whether a transaction conducted in a specific state differs from the state where transactions usually occur. If a discrepancy is identified, it may indicate a potential fraud.

| state_abbreviation | frequent_state | current_state | distance      | is_fraud |
|--------------|-------------------|--------------|----------------|----------|
| SP           | SP                | SP           | 0.000000       | 0        |
| SP           | SP                | SP           | 0.000000       | 0        |
| SP           | SP                | SP           | 0.000000       | 0        |
| SP           | SP                | SC           | 487.625352     | 1        |


### Correct Month Extraction

In addition to the aforementioned treatments, we also handled missing data and processed columns such as `new_due_date`, which was standardized so that we could correctly extract the month from the date.

#### `new_due_date` Formatting

| new_due_date_formated | month | period   |
|-----------------------|-------|----------|
| 2023-08-05            | 8     | August   |
| 2024-03-23            | 3     | March    |
| 2024-01-17            | 1     | January  |
| 2023-07-31            | 7     | July     |
| 2033-08-05            | 8     | August   |
| 2024-06-25            | 6     | June     |


***

## Exploration and Insights Generation

After preprocessing, the dataset was thoroughly explored. During this phase, we used data analysis to identify patterns, trends, and correlations that could provide relevant insights. These insights are essential for guiding decision-making and opening up new opportunities for improvement and innovation.

After completing the aforementioned data processing steps, it was time to move on to data exploration and insight generation. For this, we utilized **Pandas**, a widely used library in data science, to assist in the analysis.

Before starting the analysis, it's essential to ensure the correct imports are performed. The **ETL** import refers to the data processing file that was previously completed and discussed. The imports for **Pandas** and **Matplotlib** allow us to perform the data analysis and generate visualizations for more meaningful insights.

```python
import etl
import pandas as pd
import matplotlib.pyplot as plt
```

```python
finished_counts = df_service['periodo'].value_counts()
active_counts = df_service['periodo'].value_counts()
canceled_counts = df_service['periodo'].value_counts()
```

<table align="center">
  <tr>
    <td>
      <img src="https://github.com/user-attachments/assets/049a61da-138c-49a9-9bdb-4a709a552097" alt="Image" width="700">
    </td>
    <td>
      <table>
        <tr>
          <th>Period</th>
          <th>Finished</th>
          <th>Active</th>
          <th>Canceled</th>
        </tr>
        <tr>
          <td>August</td>
          <td>208</td>
          <td>111705</td>
          <td>42627</td>
        </tr>
        <tr>
          <td>May</td>
          <td>105</td>
          <td>7671</td>
          <td>30</td>
        </tr>
        <tr>
          <td>June</td>
          <td>41</td>
          <td>5213</td>
          <td>20</td>
        </tr>
        <tr>
          <td>July</td>
          <td>28</td>
          <td>3027</td>
          <td>89</td>
        </tr>
        <tr>
          <td>April</td>
          <td>17</td>
          <td>2797</td>
          <td>42</td>
        </tr>
        <tr>
          <td>September</td>
          <td>10</td>
          <td>1595</td>
          <td>278</td>
        </tr>
        <tr>
          <td>January</td>
          <td>12</td>
          <td>1351</td>
          <td>16</td>
        </tr>
        <tr>
          <td>February</td>
          <td>9</td>
          <td>1277</td>
          <td>41</td>
        </tr>
        <tr>
          <td>October</td>
          <td>8</td>
          <td>971</td>
          <td>138</td>
        </tr>
        <tr>
          <td>December</td>
          <td>5</td>
          <td>220</td>
          <td>27</td>
        </tr>
        <tr>
          <td>November</td>
          <td>4</td>
          <td>350</td>
          <td>63</td>
        </tr>
      </table>
    </td>
  </tr>
</table>


Count to understand how many <b>finished, active and canceled</b> exist per month.

### Count of Goods and Services

This code snippet groups the data by kind and counts the occurrences of each type.

```python
df.groupby('kind').size().sort_values()
df.groupby('kind').size().sort_values().plot(kind='barh')
```

<table align="center">
  <tr>
    <td>
      <img src="https://github.com/user-attachments/assets/ed9f2b9f-16bd-4217-a021-7f6fedf071fd" alt="Imagem" width="700">
    </td>
    <td>
      <table>
        <tr>
          <th>Kind</th>
          <th>Count</th>
        </tr>
        <tr>
          <td>services</td>
          <td>881</td>
        </tr>
        <tr>
          <td>goods</td>
          <td>180358</td>
        </tr>
      </table>
    </td>
  </tr>
</table>

Count of goods and services.

***

### Count of Goods by State

This code snippet counts the number of goods by state using the `sigla_estado` column.

```python
qtd_estado_goods = df.query('kind == "goods"')['sigla_estado'].value_counts().head()
```
<table align="center">
  <tr>
    <td>
      <img src="https://github.com/user-attachments/assets/8b9371eb-2675-4371-92e4-ecce07b00207" alt="Imagem" width="700">
    </td>
    <td>
      <table style="width: 300px;">
        <tr>
          <th>State</th>
          <th>Count</th>
        </tr>
        <tr>
          <td>SP</td>
          <td>157111</td>
        </tr>
        <tr>
          <td>CE</td>
          <td>5602</td>
        </tr>
        <tr>
          <td>MG</td>
          <td>4000</td>
        </tr>
        <tr>
          <td>PE</td>
          <td>2817</td>
        </tr>
        <tr>
          <td>SE</td>
          <td>1630</td>
        </tr>
      </table>
    </td>
  </tr>
</table>

Count of goods by state.

***

### Count and Percentage of States with the Most Canceled, Finished, and Active Transactions from the Kind Goods

The code below shows the count and percentage of `goods` type transactions for each transaction status (canceled, finished, and active).

```python
qtd_estados_canceled_goods = df.query('kind == "goods" and state == "canceled"')['sigla_estado'].value_counts().head()
porc_estados_canceled_goods = df.query('kind == "goods" and state == "canceled"')['sigla_estado'].value_counts(normalize=True).head().mul(100).round(2)
qtd_estados_finished_goods = df.query('kind == "goods" and state == "finished"')['sigla_estado'].value_counts().head()
porc_estados_finished_goods = df.query('kind == "goods" and state == "finished"')['sigla_estado'].value_counts(normalize=True).head().mul(100).round(2)
qtd_estados_active_goods = df.query('kind == "goods" and state == "active"')['sigla_estado'].value_counts().head()
porc_estados_active_goods = df.query('kind == "goods" and state == "active"')['sigla_estado'].value_counts(normalize=True).head().mul(100).round(2)
```
<table>
  <tr>
    <td align="center">
      <strong>Canceled</strong><br>
      <table>
        <tr>
          <th>State</th>
          <th>Canceled Count</th>
          <th>Canceled Percentage</th>
        </tr>
        <tr>
          <td>SP</td>
          <td>42,571</td>
          <td>99.70%</td>
        </tr>
        <tr>
          <td>BA</td>
          <td>101</td>
          <td>0.24%</td>
        </tr>
        <tr>
          <td>SC</td>
          <td>14</td>
          <td>0.03%</td>
        </tr>
        <tr>
          <td>PA</td>
          <td>5</td>
          <td>0.01%</td>
        </tr>
        <tr>
          <td>PR</td>
          <td>4</td>
          <td>0.01%</td>
        </tr>
      </table>
    </td>
    <td align="center">
      <strong>Finished</strong><br>
      <table>
        <tr>
          <th>State</th>
          <th>Finished Count</th>
          <th>Finished Percentage</th>
        </tr>
        <tr>
          <td>SP</td>
          <td>230</td>
          <td>55.56%</td>
        </tr>
        <tr>
          <td>MG</td>
          <td>59</td>
          <td>14.25%</td>
        </tr>
        <tr>
          <td>RS</td>
          <td>57</td>
          <td>13.77%</td>
        </tr>
        <tr>
          <td>SC</td>
          <td>26</td>
          <td>6.28%</td>
        </tr>
        <tr>
          <td>RJ</td>
          <td>16</td>
          <td>3.86%</td>
        </tr>
      </table>
    </td>
    <td align="center">
      <strong>Active</strong><br>
      <table>
        <tr>
          <th>State</th>
          <th>Active Count</th>
          <th>Active Percentage</th>
        </tr>
        <tr>
          <td>SP</td>
          <td>114,310</td>
          <td>85.71%</td>
        </tr>
        <tr>
          <td>CE</td>
          <td>5,602</td>
          <td>4.20%</td>
        </tr>
        <tr>
          <td>MG</td>
          <td>3,940</td>
          <td>2.95%</td>
        </tr>
        <tr>
          <td>PE</td>
          <td>2,817</td>
          <td>2.11%</td>
        </tr>
        <tr>
          <td>SE</td>
          <td>1,628</td>
          <td>1.22%</td>
        </tr>
      </table>
    </td>
  </tr>
</table>


<table>
  <tr>
    <td align="center">
      <strong>Canceled</strong><br>
      <img src="https://github.com/user-attachments/assets/c556b3af-5c74-4687-9c92-a68a165547ba" alt="Canceled" width="600">
    </td>
    <td align="center">
      <strong>Finished</strong><br>
      <img src="https://github.com/user-attachments/assets/f40acd63-733f-4a2c-afb8-38cf0e483d51" alt="Finished" width="600">
    </td>
    <td align="center">
      <strong>Active</strong><br>
      <img src="https://github.com/user-attachments/assets/aa9e15b8-5d8a-4c6f-a47a-4b50e00a71fd" alt="Active" width="600">
    </td>
  </tr>
</table>

Count and percentage of states with the most canceled, finished, and active transactions from the kind goods


***

### Count of Services by State

This code snippet counts the number of services by state using the `sigla_estado` column.

```python
qtd_estado_services = df.query('kind == "services"')['sigla_estado'].value_counts().head()
```

<table align="center"> 
  <tr> 
    <td> 
      <img src="https://github.com/user-attachments/assets/14068310-34f0-43ba-83ab-99b6538bd597" alt="Imagem" width="700"> 
    </td> 
    <td> 
      <table> 
        <tr> 
          <th>State</th> 
          <th>Count</th> 
        </tr> 
        <tr> 
          <td>SP</td> 
          <td>510</td> 
        </tr> 
        <tr> 
          <td>RJ</td> 
          <td>84</td> 
        </tr> 
        <tr> 
          <td>PA</td> 
          <td>20</td> 
        </tr> 
        <tr> 
          <td>SC</td> 
          <td>16</td> 
        </tr> 
        <tr> 
          <td>PR</td> 
          <td>9</td> 
        </tr> 
      </table> 
    </td> 
  </tr> 
</table>

Count of services by state.

***


### Count and Percentage of States with the Most Canceled, Finished, and Active Transactions from the Kind Services

The code below shows the count and percentage of `services` type transactions for each transaction status (canceled, finished, and active).

```python
qtd_estados_cancelados_services = df.query('kind == "services" and state == "canceled"')['sigla_estado'].value_counts().head()
porc_estados_canceled_services = df.query('kind == "services" and state == "canceled"')['sigla_estado'].value_counts(normalize=True).head().mul(100).round(2)
qtd_estados_finished_services = df.query('kind == "services" and state == "finished"')['sigla_estado'].value_counts().head()
porc_estados_finished_services = df.query('kind == "services" and state == "finished"')['sigla_estado'].value_counts(normalize=True).head().mul(100).round(2)
qtd_estados_active_services = df.query('kind == "services" and state == "active"')['sigla_estado'].value_counts().head()
porc_estados_active_services = df.query('kind == "services" and state == "active"')['sigla_estado'].value_counts(normalize=True).head().mul(100).round(2)
```

<table>
  <tr>
    <td align="center">
      <strong>Canceled</strong><br>
      <table>
        <tr>
          <th>State</th>
          <th>Canceled Count</th>
          <th>Canceled Percentage</th>
        </tr>
        <tr>
          <td>SP</td>
          <td>17</td>
          <td>100.00%</td>
        </tr>
      </table>
    </td>
    <td align="center">
      <strong>Finished</strong><br>
      <table>
        <tr>
          <th>State</th>
          <th>Finished Count</th>
          <th>Finished Percentage</th>
        </tr>
        <tr>
          <td>SP</td>
          <td>16</td>
          <td>45.71%</td>
        </tr>
        <tr>
          <td>SC</td>
          <td>15</td>
          <td>42.86%</td>
        </tr>
        <tr>
          <td>RJ</td>
          <td>2</td>
          <td>5.71%</td>
        </tr>
        <tr>
          <td>MG</td>
          <td>1</td>
          <td>2.86%</td>
        </tr>
        <tr>
          <td>GO</td>
          <td>1</td>
          <td>2.86%</td>
        </tr>
      </table>
    </td>
    <td align="center">
      <strong>Active</strong><br>
      <table>
        <tr>
          <th>State</th>
          <th>Active Count</th>
          <th>Active Percentage</th>
        </tr>
        <tr>
          <td>SP</td>
          <td>477</td>
          <td>80.03%</td>
        </tr>
        <tr>
          <td>RJ</td>
          <td>82</td>
          <td>13.76%</td>
        </tr>
        <tr>
          <td>PA</td>
          <td>20</td>
          <td>3.36%</td>
        </tr>
        <tr>
          <td>PR</td>
          <td>9</td>
          <td>1.51%</td>
        </tr>
        <tr>
          <td>AM</td>
          <td>4</td>
          <td>0.67%</td>
        </tr>
      </table>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center">
      <strong>Canceled</strong><br>
      <img src="https://github.com/user-attachments/assets/04a98867-1591-404e-96c5-820d40859489" alt="Canceled" width="600">
    </td>
    <td align="center">
      <strong>Finished</strong><br>
      <img src="https://github.com/user-attachments/assets/75994620-7c14-4742-8838-be8475a819b9" alt="Finished" width="600">
    </td>
    <td align="center">
      <strong>Active</strong><br>
      <img src="https://github.com/user-attachments/assets/37633db8-2998-459e-82b1-e27293bc3183" alt="Active" width="600">
    </td>
  </tr>
</table>

Count and percentage of states with the most canceled, finished, and active transactions from the kind services.

***

# Insights Generated Through Exploratory Data Analysis

## Monthly Transaction Patterns  
The analysis of completed, active, and canceled transactions reveals important trends. August stands out as a peak month for active transactions, totaling 111,705, suggesting a period of high commercial activity. This month also shows a significant number of completed transactions, indicating that marketing initiatives or seasonal factors may be contributing to the increase in successful transaction completions. However, the month also records 42,627 canceled transactions, signaling potential issues in service delivery or customer dissatisfaction that need to be addressed. Low activity in months such as April and November indicates potential opportunities to increase marketing efforts and evaluate service offerings.

## Dynamics of Goods vs. Services  
The significant discrepancy between transactions for goods (180,358) and services (881) reveals a market heavily skewed toward goods. This concentration suggests that the business is primarily focused on goods, which may impact resource allocation and overall strategy. Given the low count of services, this could be an area for growth. Developing additional services or enhancing existing ones could diversify revenue sources and improve customer offerings.

## Geographic Distribution of Goods  
The analysis of goods transactions by state shows that São Paulo (SP) dominates the dataset, accounting for 157,111 transactions. This concentration indicates that SP is a key market, requiring focused marketing and operational strategies. On the other hand, the substantial presence of goods in states like Ceará (CE) (5,602) and Minas Gerais (MG) (4,000) suggests opportunities for expansion or increased service offerings. However, the analysis of transaction status reveals that SP also accounts for the overwhelming majority of canceled transactions (99.70%). This high cancellation rate suggests issues in service delivery or specific market conditions in SP.

## Opportunities for Business Strategy Adjustments  
The insights collected regarding the status of transactions (active, completed, canceled) are crucial for refining business strategies. These strategies could encompass targeted promotions in months with lower activity to balance transaction flow, as well as investigating the causes of high cancellation rates in specific states.

The findings from this analysis not only illustrate the current state of transactions across different categories and regions but also provide a solid foundation for strategic business decisions. Addressing identified issues, such as high cancellation rates and low transaction volumes in certain periods, could lead to improved performance and profitability. Furthermore, the insights gained could guide future training of machine learning models, further refining fraud detection capabilities and overall data analysis processes.

***


# Algorithm for Predicting Scores

## Data Analysis
For the score algorithm, we decided to implement new data processing, starting with analyzing the CSV file "asset_trade_bills," which contains the columns “payer_id,” “endorser_original_id,” and “participant_id.” We noticed that the columns “payer_id” and “endorser_original_id” were linked to the IDs in the “asset_parts” CSV file, and the “participant_id” column was linked to the IDs in the “participants” CSV file.

We then merged this data into a single CSV file, complemented by joining the data from the "asset_registers" CSV file, also linked by IDs. This resulted in a complete file containing all the trade bill data.

## Data Processing score

To generate insights on the score, we needed to clean up the data, as there were many columns with unnecessary information and a high number of null values.

```
df = df.drop(columns=['id_x', 'number', 'new_due_date', 'nfe_number', 'nfe_series', 'contact_phone_number_x', 'contact_phone_number_y', 'contact_phone_number', 'contact_email_x', 'finished_at', 'created_at_x', 'updated_at_x', 'new_due_date.1', 'contact_email_y', 'created_at_y', 'updated_at_y', 'invoice_number', 'authorized_third_party_id', 'paymaster_id', 'update_reason_kind' ], axis=1)
```

After cleaning the columns, we corrected date columns, document ID values (to integers), and removed rows with null values.

## Duplicate Classification Algorithm

With the data cleaned, we began analyzing it and noticed that for each user type, there was an associated trade bill, even if the trade bill was linked to all three types of users. However, by focusing on just one user type, we could see that each user still had a related trade bill. Based on this, we created a new table containing the total number of canceled, active, and finalized trade bills, along with the summed monetary value for each user type.

```
# Agrupamento por payer_id
df_payer = df.groupby('document_number_x').agg(
    total_canceladas_payer=('state_x', lambda x: (x == 'canceled').sum()),
    total_ativas_payer=('state_x', lambda x: (x == 'active').sum()),
    total_finalizadas_payer=('state_x', lambda x: (x == 'finished').sum()),
    total_valor_payer=('value', 'sum')
).reset_index()

# Agrupar por endorser_original_id
df_endorser = df.groupby('document_number_y').agg(
    total_canceladas_endorser=('state_x', lambda x: (x == 'canceled').sum()),
    total_ativas_endorser=('state_x', lambda x: (x == 'active').sum()),
    total_finalizadas_endorser=('state_x', lambda x: (x == 'finished').sum()),
    total_valor_endorser=('value', 'sum')
).reset_index()

# Agrupar por participant_id_x
df_participant = df.groupby('document_number').agg(
    total_canceladas_participant=('state_x', lambda x: (x == 'canceled').sum()),
    total_ativas_participant=('state_x', lambda x: (x == 'active').sum()),
    total_finalizadas_participant=('state_x', lambda x: (x == 'finished').sum()),
    total_valor_participant=('value', 'sum')
).reset_index()

```
For each user type, we analyzed the highest value for each trade bill status and its total monetary value.

**Top 1 - Payer Id**

<img width="667" alt="{C6A68368-8FDA-4458-BB24-B5672F007494}" src="https://github.com/user-attachments/assets/c26e4ca2-00dc-4907-8ac8-41d4ab4b91bd">

**Top 1 - Endorser Id**

<img width="709" alt="{5380ECBE-3B56-46FA-8FC3-6A2E3A6EC95E}" src="https://github.com/user-attachments/assets/b04c6fed-6755-42a7-92d1-5dbb7c168ca1">

However, when analyzing the overall participant grouping, we observed outliers in the data, with some columns showing very high values. As a result, we decided to exclude participant data from our analysis.

<img width="674" alt="{3712AE44-CCD4-4ECF-B05A-86CE9038F604}" src="https://github.com/user-attachments/assets/6fd9e559-61c5-44af-9654-8b4f182f24e7">

After this decision, we removed the top 1 entries for each user type to improve data processing. We renamed the columns for consistency and merged both generated tables into a single file, placing the payer data first, followed by the endorser data.

```
# Renomear colunas para manter consistência
df_payer = df_payer.rename(columns={'document_number_x': 'document_number', 'total_canceladas_payer': 'total_canceladas', 'total_ativas_payer': 'total_ativas', 'total_finalizadas_payer': 'total_finalizadas', 'total_valor_payer': 'total_valor'})

df_endorser = df_endorser.rename(columns={'document_number_y': 'document_number', 'total_canceladas_endorser': 'total_canceladas', 'total_ativas_endorser': 'total_ativas', 'total_finalizadas_endorser': 'total_finalizadas', 'total_valor_endorser': 'total_valor'})

# Concatenar as tabelas
df_consolidado = pd.concat([df_payer, df_endorser], ignore_index=True)

```

<img width="499" alt="{72011A32-FA83-49F3-8BF9-3F4F3353C1B7}" src="https://github.com/user-attachments/assets/0d3e3105-7c14-4010-88fb-03ae757b8743">

## Score Calculation

After conducting analysis and generating insights, we developed a score prediction model using these total values. However, to create a predictive model, we needed to generate a score formula that would allow the AI to refine it based on the data and provide a solid training base for the model, resulting in a score calculation that closely approximates reality.

The score was initially based on weights ranging from 0 to 0.9, summing the values and subtracting the total number of canceled bills. Our first challenge was managing the total monetary value, which was significantly higher than the bill totals (which ranged from 1 to 1,000), while the monetary values reached into the millions, skewing the score excessively.

To address this, we adjusted the score calculation by altering the total monetary value field.

## Score with Categorized Total Monetary Value
The first scoring model used a categorized total monetary value field, assigning scores based on value ranges as shown below:

- 0 to 1.000 = 0.1
- 1.000 to 10.000 = 0.2
- 10.000 to 50.000 = 0.3
- 50.000 to 100.000 = 0.4
- 100.000 to 1.000.000 = 0.5
- 1.000.000 and above = 0.6

```
# Valor Categorico
bins = [0, 1000, 10000, 50000, 100000, 1000000, np.inf]
labels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
df_media_desvio['total_valor_categoria'] = pd.cut(df_media_desvio['total_valor'], bins=bins, labels=labels)
df_media_desvio['total_valor_categoria'] = df_media_desvio['total_valor_categoria'].astype(float)

```

Using this new categorization, we were able to generate a score value as shown in the model below. However, this value felt somewhat abstract, so we opted to use percentages, allowing for more detailed score analysis while maintaining simplicity and versatility.

```
# SCORE Categorico
df_media_desvio['score_category'] = (
    (df_media_desvio['total_finalizadas'] * 0.7) + 
    (df_media_desvio['total_ativas'] * 0.05) +   
    (df_media_desvio['total_valor_categoria'] * 0.25) - 
    (df_media_desvio['total_canceladas'] * 0.5) 
)

# Normalizando o score para uma escala percentual
df_media_desvio['score_percentage_category'] = (
    (df_media_desvio['score_category'] - df_media_desvio['score_category'].min()) /
    (df_media_desvio['score_category'].max() - df_media_desvio['score_category'].min()) * 
    100
)
```

![image](https://github.com/user-attachments/assets/7ca5de57-4609-4b13-9ed5-37a553b1082a)

## Regression Model with Categorized Monetary Value Score

After processing the data and calculating the score, we developed a regression model to learn the underlying formula that best fits the data for score prediction. The flexibility of the model allows for the inclusion of new features (such as new trade bill characteristics), and the simplicity and interpretability of the model work well with data showing linear relationships between variables.

The goal is for the AI to refine this formula based on the data and use it to predict new scores for future data.

The score is calculated based on multiple variables (some linear, others categorized), and the use of regression helps identify the importance of variables through the "Feature Importance" graph. This shows which variables (e.g., total_active or total_canceled) are most relevant to the score calculation.

```
# Definindo as variáveis preditoras (features) e a variável alvo (target)
X = df_media_desvio[['total_canceladas', 'total_ativas', 'total_finalizadas', 'total_valor_categoria']]
y = df_media_desvio['score_percentage_category'] # score_percentage

# Separar os dados em conjuntos de treino e teste (80% treino, 20% teste)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Criar e treinar o modelo de árvore de decisão
tree_model = DecisionTreeRegressor(random_state=42)
tree_model.fit(X_train, y_train)

# Fazer previsões com o conjunto de teste
y_pred = tree_model.predict(X_test)

# Avaliar o desempenho do modelo
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse}")
print(f"R² Score: {r2}")
```

Generating results:

Mean Squared Error (MSE): 0.2458024464404949 MSE indicates how far the predictions are from the actual values. The lower the better.

R² Score: 0.930747465905371 The R² score represents the proportion of score variability that the model can explain. A value closer to 1 indicates a better model.

At first glance, the values looked good, so we plotted the feature importance graph. To our surprise, the most important column was "total_canceled," followed by "total_active," while other important variables had little influence on the model.

![output-1](https://github.com/user-attachments/assets/4e646a56-f391-44a0-821e-e83c0d4c4af0)

Upon further review, we found issues and tested the score generation for this model, arriving at 11.3% for 10,000 finalized trade bills with a value range of 1,000,000 and above, concluding that the model did not fit the development objectives.

```
new_data1 = {
    'total_canceladas': [0],
    'total_ativas': [0],
    'total_finalizadas': [10000],
    'total_valor_categoria': [0.6]
}
new_df = pd.DataFrame(new_data1)

predicted_score = tree_model.predict(new_df)

# Exibir a previsão
print(f'O score previsto para os novos dados é: {predicted_score[0]}')
```

- The predicted score for the new data was: 11.325

### Conclusion Categorized Monetary Value Score

Given the results, we revisited the data analysis and processing, discovering that the use of categorized monetary values resulted in an overly broad interpretation with less precision than desired. As a result, we decided to change the score calculation, as adjusting the calculation weights still did not resolve the issue with using categorized monetary values.

## Score with Normalized Total Monetary Value

Since the previous model did not meet our expectations, we explored alternative methods for calculating the score in a way that would not deviate too far from the expected results while providing a robust test base for developing a new formula.

After further study, we discovered that normalizing the data could prevent extreme values from disproportionately influencing the score.

For our second model, we tested the Z-Score Normalization for monetary values. This technique subtracts the mean and divides by the standard deviation, transforming the data in terms of how many standard deviations they are from the mean.

```
# Normalização do valor_total
scaler = StandardScaler()
df_media_desvio['valor_normalizado'] = scaler.fit_transform(df_media_desvio[['total_valor']])
```

![image-1](https://github.com/user-attachments/assets/0eb995c9-e388-4041-b09c-5353552c6605)

Using the normalized value, we calculated the score by maintaining the weights, summing the values, and subtracting the total canceled.

```
#SCORE Normalizado
df_media_desvio['score_normalized'] = (
    (df_media_desvio['total_finalizadas'] * 0.5) +  
    (df_media_desvio['total_ativas'] * 0.05) +       
    (df_media_desvio['valor_normalizado'] * 0.45) -  
    (df_media_desvio['total_canceladas'] * 0.5)      
)
# Normalizando o score para uma escala percentual
df_media_desvio['score_percentage_normalized'] = (
    (df_media_desvio['score_normalized'] - df_media_desvio['score_normalized'].min()) /
    (df_media_desvio['score_normalized'].max() - df_media_desvio['score_normalized'].min()) * 
    100
)
```

![image-2](https://github.com/user-attachments/assets/027998a8-4e07-4309-8cb9-752fd5edcfbc)


Initially, the expected results of this new score calculation aligned with our metrics, so we used it to retrain the regression model for analysis of the Mean Squared Error (MSE), R² Score, and Feature Importance chart.

```
# Definindo as variáveis preditoras (features) e a variável alvo (target)
X = df_media_desvio[['total_canceladas', 'total_ativas', 'total_finalizadas', 'valor_normalizado']]
y = df_media_desvio['score_percentage_normalized'] # score_percentage

# Separar os dados em conjuntos de treino e teste (80% treino, 20% teste)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Criar e treinar o modelo de árvore de decisão
tree_model = DecisionTreeRegressor(random_state=42)
tree_model.fit(X_train, y_train)

# Fazer previsões com o conjunto de teste
y_pred = tree_model.predict(X_test)

# Avaliar o desempenho do modelo
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse}")
print(f"R² Score: {r2}")

```
- Mean Squared Error (MSE): 0.5196704534920126
- R² Score: 0.8695899006005859

Although the analysis was not as strong as in the previous model, we decided to plot the importance of each column to verify if this new model made sense.

The ideal scenario for our model was for the importance of the data to be relatively balanced, focusing on monetary value, total_finalized, total_active, and finally, total_canceled, to balance these values.

Upon reviewing the graph, it approached the desired importance order but with values still quite far apart.

![image-3](https://github.com/user-attachments/assets/33389eb4-3a14-4e91-9ba9-94c58986c111)

We tested the new model using finalized = 10,000 and a total value of 500, expecting a high percentage score.

```
new_data1 = {
    'total_canceladas': [0],
    'total_ativas': [0],
    'total_finalizadas': [10000],
    'valor_normalizado': [500.00]    
}

# Convertendo o dicionário para um DataFrame para o modelo fazer previsões
new_df = pd.DataFrame(new_data1)

scaler = StandardScaler()
new_df['valor_normalizado'] = scaler.fit_transform(new_df[['valor_normalizado']])

# Fazer a previsão do score para esses novos dados
predicted_score = tree_model.predict(new_df)

# Exibir a previsão
print(f'O score previsto para os novos dados é: {predicted_score[0]}')
```

- The predicted score for the new data was: 49.18353947856839

The expected result was close to our target, so we tested a higher value for active bills, which was influencing the score. For the test, we set 10 finalized bills, kept the total monetary value at 500, and set the active total to 1,000, expecting a lower return since there were few finalized bills and a low monetary value.

```
new_data1 = {
    'total_canceladas': [0],
    'total_ativas': [1000],
    'total_finalizadas': [10],
    'valor_normalizado': [500.00]    
}

# Convertendo o dicionário para um DataFrame para o modelo fazer previsões
new_df = pd.DataFrame(new_data1)

scaler = StandardScaler()
new_df['valor_normalizado'] = scaler.fit_transform(new_df[['valor_normalizado']])

# Fazer a previsão do score para esses novos dados
predicted_score = tree_model.predict(new_df)

# Exibir a previsão
print(f'O score previsto para os novos dados é: {predicted_score[0]}')
```
- The predicted score for the new data was: 85.89799628251448

The result was unexpectedly high, as a total of 1,000 active bills should not have yielded such a high score.

### Conclusion Normalized Total Monetary Value

Given the results, we returned to the data analysis and processing. While normalization proved useful, in cases where the data is close to the mean, the normalized values can fall within a very narrow range, lacking the desired precision. Thus, we decided to adjust the score calculation again, as simply altering the weights was insufficient.

## Score with Log-Scaled Total Monetary Value

The previous model performed slightly worse than the first one, so we analyzed it further and explored more alternatives for calculating the score.

Upon examining some metrics for highly granular values, we discovered logarithmic scaling, which is a logarithmic transformation to reduce the amplitude of large values, smoothing the effects of high values and making them more comparable to smaller ones.

The basic formula for logarithmic scaling is:

```
\text{{log(valor)}} = \log(\text{{valor_total}} + 1)

Adicionar 1 evita que o log de 0 cause um erro.
```

After studying logarithmic scaling, we decided to implement it into the model for total monetary values. To integrate this function into the model, we needed to adjust the transformation format to fit our system.

This resulted in the following formula:

```
df_media_desvio['valor_log'] = np.log1p(df_media_desvio['total_valor'])

```
![image-4](https://github.com/user-attachments/assets/8f77f744-7034-4479-87a3-46ba9fe16688)

When analyzing the data output, we noticed that the monetary values were regularized, but to verify the correctness of this calculation, we needed to create a formula to use it in generating the score.

We decided to use the previous score and adapt it to the log-scaled value, generating the following formula:

```
# SCORE Logarizado
df_media_desvio['score'] = (
    ((df_media_desvio['total_finalizadas'] * 0.50) +   
    (df_media_desvio['total_ativas'] * 0.05) 
    (df_media_desvio['valor_log'] * 0.45)) -  
    (df_media_desvio['total_canceladas'] * 0.50) 
)


# Normalizando o score para uma escala percentual
df_media_desvio['score_percentage'] = (
    (df_media_desvio['score'] - df_media_desvio['score'].min()) /
    (df_media_desvio['score'].max() - df_media_desvio['score'].min()) * 
    100
)

```

For the formula, we applied weights according to the importance of the data for the calculation, then computed the score and percentage for the model to train with data already in percentage format.

![image-5](https://github.com/user-attachments/assets/8c7673ad-ef26-42c1-805f-d78a6f4ca786)

Initially, the results were within the expected metrics, so we decided to build a model using the data.

```
# Regressão

# Definindo as variáveis preditoras (features) e a variável alvo (target)
X = df_media_desvio[['total_canceladas', 'total_ativas', 'total_finalizadas', 'valor_log']]
y = df_media_desvio['score_percentage'] # score_percentage

# Separar os dados em conjuntos de treino e teste (80% treino, 20% teste)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Criar e treinar o modelo de árvore de decisão
tree_model = DecisionTreeRegressor(random_state=42)
tree_model.fit(X_train, y_train)

# Fazer previsões com o conjunto de teste
y_pred = tree_model.predict(X_test)

# Avaliar o desempenho do modelo
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse}")
print(f"R² Score: {r2}")

```
- Mean Squared Error (MSE): 0.1443789786187739
- R² Score: 0.9664541282858784

![image-6](https://github.com/user-attachments/assets/ce0afa16-1a00-4c0b-8ca3-dac1aa8b302f)

Analyzing the model's performance, we noticed it outperformed previous models. We then plotted the importance chart to check if the column importance was balanced, and to our surprise, the chart appeared as expected, but with an order that suggested adjusting the importance by correctly distributing the weights.

To confirm the use of the log-scaled value model, we decided to test it with new data to determine whether altering the weights was necessary or if we needed to revise our analysis.

```
new_data2 = {
    'total_canceladas': [0],
    'total_ativas': [10],
    'total_finalizadas': [300],
    'valor_log': [5000]    
}

# Convertendo o dicionário para um DataFrame para o modelo fazer previsões
new_df = pd.DataFrame(new_data2)

new_df['valor_log'] = np.log1p(new_df['valor_log'])

# Fazer a previsão do score para esses novos dados
predicted_score = tree_model.predict(new_df)

# Exibir a previsão
print(f'O score previsto para os novos dados é: {predicted_score[0]}')
```
- The predicted score for the new data is: 44.99333672793179

From this result, we observed that the model performed well in the first test. One standout finding was that when we adjusted the value of canceled items, the percentage decreased, significantly impacting the calculation. This behavior is expected since the score should decrease with cancellations, which was successfully reflected in this model.

```
new_data2 = {
    'total_canceladas': [15],
    'total_ativas': [10],
    'total_finalizadas': [300],
    'valor_log': [5000]    
}

# Convertendo o dicionário para um DataFrame para o modelo fazer previsões
new_df = pd.DataFrame(new_data2)

new_df['valor_log'] = np.log1p(new_df['valor_log'])

# Fazer a previsão do score para esses novos dados
predicted_score = tree_model.predict(new_df)

# Exibir a previsão
print(f'O score previsto para os novos dados é: {predicted_score[0]}')
```
- The predicted score for the new data is: 39.65889952929816

### Changes to the Log-Scaled Monetary Value Model

Now that we've decided on the model to use, we had to adjust the weights in the calculation and analyze the importance chart with new data tests to ensure we were on the right track.

![image-6](https://github.com/user-attachments/assets/5b79aba6-6ed1-44ae-849f-75eb66f6c7ff)

Reviewing the importance chart from the last model, to reflect the appropriate importance for total completed, monetary value, total active, and total canceled, the following adjustments were necessary:

- Lower the weights for total active and total canceled
- Increase the weights for total completed and monetary value.

Following this idea, the logic used to generate the weights was:

- total completed + total active + log value = 1.16
- total canceled received a remainder of 0.16 to subtract from the total sum.

```
df_media_desvio['score'] = (
    ((df_media_desvio['total_finalizadas'] * 0.70) +   
    (df_media_desvio['total_ativas'] * 0.01) +       
    (df_media_desvio['valor_log'] * 0.45)) -  
    (df_media_desvio['total_canceladas'] * 0.16)      
)
```

![image-7](https://github.com/user-attachments/assets/e94c4027-202e-41ac-8bd3-eb454c54e9f7)

- Mean Squared Error (MSE): 0.442883796935913
- R² Score: 0.9457468760176727

![image-8](https://github.com/user-attachments/assets/bdfe4e91-bfdc-4395-86f8-ba4c4fe317e5)

Upon reviewing the results, the model didn't score as high as we'd like, but the MSE stayed below 1, and the R² score was not far from 1.

The chart showed that we were on the right path, though the monetary value was disproportionately high compared to the rest, which were more balanced but still undervalued.

Deciding that the results still weren't meeting our expectations, we adjusted the weights again.

This process led us to an ideal weight distribution that returned the desired importance, as seen in the following weights:

```
df_media_desvio['score'] = (
    ((df_media_desvio['total_finalizadas'] * 0.77) +  
    (df_media_desvio['total_ativas'] * 0.015) +      
    (df_media_desvio['valor_log'] * 0.27)) - 
    (df_media_desvio['total_canceladas'] * 0.10)      
)
```

The method for finding the weights that best matched the expected metrics was analytical, with weight adjustments causing corresponding changes in data importance.

- Mean Squared Error (MSE): 0.9183309249276366
- R² Score: 0.8853704952027543

![image-9](https://github.com/user-attachments/assets/f90d1739-0fbf-4d94-bf33-4262719530da)

While the model deviated slightly in MSE and R² results, the column importance matched our expectations, so we decided to test the model with new data.

```
new_data2 = {
    'total_canceladas': [15],
    'total_ativas': [10],
    'total_finalizadas': [300],
    'valor_log': [5000]    
}

# Convertendo o dicionário para um DataFrame para o modelo fazer previsões
new_df = pd.DataFrame(new_data2)

new_df['valor_log'] = np.log1p(new_df['valor_log'])

# Fazer a previsão do score para esses novos dados
predicted_score = tree_model.predict(new_df)

# Exibir a previsão
print(f'O score previsto para os novos dados é: {predicted_score[0]}')

```
- The predicted score for the new data is: 31.525295725868496


```
new_data2 = {
    'total_canceladas': [0],
    'total_ativas': [10],
    'total_finalizadas': [300],
    'valor_log': [25000]    
}

# Convertendo o dicionário para um DataFrame para o modelo fazer previsões
new_df = pd.DataFrame(new_data2)

new_df['valor_log'] = np.log1p(new_df['valor_log'])

# Fazer a previsão do score para esses novos dados
predicted_score = tree_model.predict(new_df)

# Exibir a previsão
print(f'O score previsto para os novos dados é: {predicted_score[0]}')
```
- The predicted score for the new data is: 57.92474082104031

### Conclusion Log-Scaled Total Monetary Value

After testing the models, we found that the log-scaled monetary value model best suited our problem. We conducted further tests and analyses to fine-tune the data importance as planned.

The tests confirmed that the model produced the expected results. However, we continued researching the use of a more suitable predictive model and found that the Random Forest model would be better for our needs.

## Random Forest Predictive Model

Since our score calculation is based on multiple (some linear) variables, we analyzed two models: Random Forest and Gradient Boosting Machine (GBM). These models typically capture interactions between different variables well, without the overfitting risk seen with regression model.

In our case, we chose Random Forest for its robustness, especially in handling complex data, as it is less prone to overfitting.

We created a model using the linear regression metrics:

```
# Definindo as variáveis preditoras (features) e a variável alvo (target)
X = df_media_desvio[['total_canceladas', 'total_ativas', 'total_finalizadas', 'valor_log']]
y = df_media_desvio['score_percentage'] # score_percentage

# Separar os dados em conjuntos de treino e teste (80% treino, 20% teste)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modelo Random Forest:
from sklearn.ensemble import RandomForestRegressor

# Criar e treinar o modelo de Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Fazer previsões com o conjunto de teste
y_pred_rf = rf_model.predict(X_test)

# Avaliar o modelo
mse_rf = mean_squared_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print(f'Random Forest - Mean Squared Error: {mse_rf}')
print(f'Random Forest - R² Score: {r2_rf}')
```
- Mean Squared Error: 1.0670484742780475
- R² Score: 0.8668070138106397

The model didn't perform as well as the linear regression model in terms of MSE and R², but to ensure a fair comparison, we applied the same test data to both models.

```
new_data2 = {
    'total_canceladas': 15,
    'total_ativas': 10,
    'total_finalizadas': 300,
    'valor_log': 5000   
}

new_data_df = pd.DataFrame([new_data2])

new_data_df['valor_log'] = np.log1p(new_data_df['valor_log'])

# Fazendo a previsão usando o modelo Random Forest
predicted_score = rf_model.predict(new_data_df)

print(f'Previsão do score para os dados fictícios: {predicted_score[0]}')
```
- Predicted score for the test data: 41.8506919642716

```
new_data3 = {
    'total_canceladas': 0,
    'total_ativas': 10,
    'total_finalizadas': 300,
    'valor_log': 25000    
}

new_data_df = pd.DataFrame([new_data3])

new_data_df['valor_log'] = np.log1p(new_data_df['valor_log'])

# Fazendo a previsão usando o modelo Random Forest
predicted_score = rf_model.predict(new_data_df)

print(f'Previsão do score para os dados fictícios: {predicted_score[0]}')
```
- Predicted score for the test data: 55.65989417019893

### Conclusion Random Forest Predictive Model

Analyzing the data from the Random Forest model, we observed slightly higher scores for cases with completed totals and significant monetary values after subtracting cancellations. In cases with higher monetary values but zero cancellations, the scores were lower.

We concluded that the model slightly adjusted the score values, though the difference between the two models wasn't substantial. However, we opted for the Random Forest model as it showed a slight improvement in results, which, for our needs, represents significant progress, particularly if data volume and complexity increase in the future.


***

## Duplicate Forecast Algorithm

### Duplicate Analysis

For the algorithm to forecast the total number of duplicates in the months following the current month, we decided to process the data in a way that allows us to sum all duplicates, whether their status is canceled, active, or finalized. This will enable reconciliation and comparison between the forecasted data and the received data.

## Duplicate Data Processing

To calculate the total number of duplicates, we needed to process the dates on which the duplicates were created. This allowed us to extract the month and year of each duplicate's creation and group them by month and year.

```
df['created_at'] = pd.to_datetime(df['created_at'])

# Extrai o mês da coluna de datas
df['mes_referencia'] = df['created_at'].dt.month
# Extrai o ano da coluna de datas
df['ano_referencia'] = df['created_at'].dt.year

# Agora podemos agrupar por mês e período (antes ou após o dia 15) e contar os registros (total_registros)
df_mensal = df.groupby(['mes_referencia', 'ano_referencia']).agg(
    total_registros=('id_x', 'size')
).reset_index()

df_anual = df_mensal[df_mensal['ano_referencia'] == 2024]

display(df_anual) 

```
With this processing, we generated the following result:

![image](https://github.com/user-attachments/assets/8358cfe5-3585-40e8-ad04-e12c7964707d)

### Duplicate Total Forecast Algorithm

After processing the dates and grouping the number of duplicates by month and year, we gained insights into how to make this forecast. For this analysis, we decided to use the ARIMA model due to its practicality, ability to handle small datasets, and faster implementation.

To improve the precision of the ARIMA model, we conducted analyses with specific hyperparameters. For this, we used auto_arima, a function that generates the best values for the parameters P, D, and Q.

```
# Ajustando o modelo ARIMA com auto_arima
model = auto_arima(df_mensal['total_registros'], 
                   start_p=0, start_q=0, 
                   max_p=10, max_q=10, max_order=10, 
                   test='adf', 
                   stepwise=True, 
                   trace=True, 
                   seasonal=False)

# Resumo do modelo ajustado
print(model.summary())
```
After running auto_arima, the result was ARIMA(1,2,1):

![image-1](https://github.com/user-attachments/assets/cde10dcf-5edd-4efa-bc84-77350ff51f83)

With this P, D, and Q configuration, we decided to continue to see the forecasted results:

```
modelo = ARIMA(df_anual['total_registros'], order=(1,2,1))
model_fit = modelo.fit()

#Previsão do proximo mes
forecast = model_fit.forecast(steps=2)
forecast_df = pd.DataFrame({'predicted': forecast})


forecast_df = forecast_df.astype(int)
display(forecast_df)
```
We generated the following two forecasts:

![image-2](https://github.com/user-attachments/assets/a4cb9534-27ec-40b1-80be-7760bb65cbec)

We analyzed the forecasted data and noticed it was slightly higher than expected. To better understand, we plotted the results. While they were close to expectations, the results were not as satisfactory as anticipated.

![image-3](https://github.com/user-attachments/assets/070c727e-1da8-4bcf-9ad8-497762e8283e)

To refine the analysis, we excluded the last two months and reran the forecast. The ARIMA model produced the following result:

![image-4](https://github.com/user-attachments/assets/5a783b33-e07e-4675-b4db-9bd83724330c)

![image-7](https://github.com/user-attachments/assets/aceecc6d-fc5e-4c7c-a04d-095524aaf31a)

Based on this, we discarded this value for the model.

### Forecast with New ARIMA Value

After observing that the previous model was far off the mark, we decided to test different values for ARIMA to produce a forecast closer to the average. By excluding the last two months, we achieved an acceptable forecast.

We arrived at the current ARIMA value used: ARIMA(1,1,0). This value was determined through multiple parameter tests. The forecast for the two months following the current month was:

```
modelo = ARIMA(df_anual['total_registros'], order=(1,1,0))
model_fit = modelo.fit()

#Previsão do proximo mes
forecast = model_fit.forecast(steps=2)

forecast_df = pd.DataFrame({'predicted': forecast})


forecast_df = forecast_df.astype(int)
display(forecast_df)
```
![image-5](https://github.com/user-attachments/assets/36739150-5a4f-44b3-8164-93489dd130c3)

Initially, the value was slightly below expectations, but when plotted, it was closer to the curve than anticipated:

![image-6](https://github.com/user-attachments/assets/da68f291-7019-4279-87c9-1d8e7a1646a8)

As before, we excluded the last two months to refine the model's forecast accuracy. While the predicted months were slightly below expectations, the results after the exclusion aligned closely with expectations. This was the only model that did not return absurd or negative values.

![image-8](https://github.com/user-attachments/assets/dbe4d609-8aec-4831-a34d-aa0dc0a521d0)

![image-9](https://github.com/user-attachments/assets/6164de0a-eae0-4d07-bdb7-f8add8932859)

### Conclusion Previson

Through new tests with the ARIMA model, we found that the value generated by auto_arima was unsuitable for our project. The newly identified value (ARIMA(1,1,0)) met expectations. Thus, we decided to use it to forecast the upcoming months. By processing the CSV data with the duplicates, the system will group them by month and year and generate forecasts. This ensures the model achieves the intended goal.


***

# Development of Payment Clustering by State with K-Means

## Objective
A process was developed to cluster payment stations based on states using the K-Means algorithm. The goal was to identify patterns and segment payment stations into clusters, allowing visualization of the number of stations in each state. This clustering enables a more detailed analysis of the geographical distribution of stations, facilitating strategic decision-making.

## Functionality
The clustering was performed using the K-Means algorithm, which segments data into clusters (groups) based on the characteristics of the payment stations, such as the volume of transactions and geographical distribution. Applying this algorithm helps identify groups of states with similar characteristics, providing a deeper understanding of the concentration and organization of the stations.

The final result is a visualization showing the number of toll payment stations in each state, categorized into clusters. This clustering facilitates the analysis of regions with similar behaviors and provides detailed insights for resource optimization and expansion strategies.

---

## Benefits of Choosing K-Means

### 1. Simplicity and Efficiency
K-Means is one of the simplest and most efficient clustering algorithms, making it easy to implement and understand. Its ability to handle large volumes of data makes it ideal for quickly and effectively clustering toll payment stations without requiring excessive computational resources.

### 2. Scalability
K-Means is highly scalable, enabling its use with datasets of varying sizes. Given that the number of toll payment stations can be significant, K-Means' scalability ensures the algorithm can process large amounts of data without compromising performance.

### 3. Identification of Geographic and Operational Patterns
The main advantage of K-Means over other clustering algorithms is its ability to identify geographic and operational patterns in large datasets. It is effective in segmenting states based on common characteristics, such as transaction volume or geographic proximity, making it easier to understand regional dynamics.

### 4. Easy Interpretation and Visualization
Since K-Means produces clearly defined clusters, it facilitates the visualization and interpretation of grouped data. For toll payment stations, this means that groups of states with similar behaviors can be quickly identified, simplifying analysis and generating practical insights.

### 5. Flexibility in Defining the Number of Clusters
K-Means allows adjusting the number of clusters (K) according to project needs, offering flexibility in the analysis. For toll payment stations, the number of clusters can be determined based on the desired granularity for segmenting stations, enabling precise adaptation to analysis objectives.

### 6. Fast Computation
K-Means is a fast algorithm, which is essential for analyzing large data volumes. This speed allows quick adjustments to clusters, enabling exploration of different grouping configurations and fine-tuning them based on the obtained results.

---


# Implementation of State Grouping with K-Means

## Introduction
This document describes the process of data analysis and clustering using the K-Means algorithm. The goal is to segment Brazilian states based on their geographic characteristics and the number of duplicates, using interactive visualizations and exploratory analyses to help understand patterns in the data.


## Code Details

### 1. Importing Libraries
```python
import pandas as pd
import numpy as np
import folium
import plotly.express as px
import matplotlib.pyplot as plt
import matplotlib.colors
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from folium.plugins import MarkerCluster
from kneed import KneeLocator
```

### 2. Loading the Data
```python
df = pd.read_csv('data/estado_lat_lon_duplicatas.csv')
```
Loads a CSV file containing state data, geographic coordinates (latitude and longitude), and the total number of duplicates.

### 3. Handling Null Values
```python
if df.isnull().values.any():
    print("Tratando valores nulos...")
    df = df.dropna()
```
Checks for null values in the dataframe and removes them using dropna(). This is important as it eliminates inconsistent data that could affect the quality of the analysis.

### 4. Normalizing Variables
```python
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df[['latitude', 'longitude', 'total_duplicatas']])
```
Normalizes the values so that all variables have the same scale. This is crucial to prevent variables with larger magnitudes (like total_duplicatas) from unduly influencing the model's result.

### 5. Determining the Optimal Number of Clusters
```python
def calculate_wcss(data):
    wcss = []
    for k in range(1, 11):
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(data)
        wcss.append(kmeans.inertia_)
    return wcss

def optimal_number_of_clusters(wcss):
    knee = KneeLocator(range(1, len(wcss) + 1), wcss, curve="convex", direction="decreasing")
    return knee.knee

inertia = calculate_wcss(df_scaled)

plt.figure(figsize=(8, 6))
plt.plot(range(1, 11), inertia, marker='o', linestyle='--')
plt.title('Método do Cotovelo')
plt.xlabel('Número de Clusters (k)')
plt.ylabel('Inércia')
plt.show()

n_clusters = optimal_number_of_clusters(inertia)
print(f"Número ótimo de clusters: {n_clusters}")
```
The code implements the  <b> Elbow Method </b> to calculate the inertia for different values of k and identifies the point where inertia reduction stabilizes. 
<b> KneeLocator: </b> Automates the process of selecting the optimal number of clusters. <br>
This implementation is important because it helps determine the ideal number of clusters. <br>

![image](https://github.com/user-attachments/assets/1e5806d9-b138-4111-8a5b-b8dddce3f94f)

<br>
The graph above presents the result of the Elbow Method, with the optimal number of clusters being: <b> 4 </b>

### 6. Applying K-Means
```python
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
df['Cluster'] = kmeans.fit_predict(df_scaled)

print(df[['sigla_estado', 'Cluster']])
```
Applies the K-Means algorithm to the normalized data and assigns a cluster label to each state. This is important as it identifies groups of states with similar characteristics.

| Sigla Estado | Cluster |
|--------------|---------|
| AL           | 3       |
| AM           | 2       |
| AP           | 2       |
| BA           | 3       |
| CE           | 3       |
| ES           | 0       |
| GO           | 0       |
| MA           | 3       |
| MG           | 0       |
| MS           | 0       |
| MT           | 2       |
| PA           | 2       |
| PB           | 3       |
| PE           | 3       |
| PI           | 3       |
| PR           | 0       |
| RJ           | 0       |
| RN           | 3       |
| RS           | 0       |
| SC           | 0       |
| SE           | 3       |
| SP           | 1       |
| TO           | 2       |

### 7. Saving and Visualizing Grouped Data
```python
novo_arquivo_csv = 'data/estado_clusters.csv'
df.to_csv(novo_arquivo_csv, index=False)

df = pd.read_csv('data/estado_clusters.csv')
df.head(27)
```

<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>sigla_estado</th>
      <th>total_duplicatas</th>
      <th>latitude</th>
      <th>longitude</th>
      <th>Cluster</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>AL</td>
      <td>102</td>
      <td>-9.6445</td>
      <td>-35.7378</td>
      <td>3</td>
    </tr>
    <tr>
      <th>1</th>
      <td>AM</td>
      <td>57</td>
      <td>-3.0986</td>
      <td>-60.0219</td>
      <td>2</td>
    </tr>
    <tr>
      <th>2</th>
      <td>AP</td>
      <td>4</td>
      <td>-1.4478</td>
      <td>-51.7731</td>
      <td>2</td>
    </tr>
    <tr>
      <th>3</th>
      <td>BA</td>
      <td>1323</td>
      <td>-12.9714</td>
      <td>-38.5014</td>
      <td>3</td>
    </tr>
    <tr>
      <th>4</th>
      <td>CE</td>
      <td>5602</td>
      <td>-3.7197</td>
      <td>-38.5389</td>
      <td>3</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ES</td>
      <td>203</td>
      <td>-19.1953</td>
      <td>-40.2927</td>
      <td>0</td>
    </tr>
    <tr>
      <th>6</th>
      <td>GO</td>
      <td>102</td>
      <td>-16.6749</td>
      <td>-49.2455</td>
      <td>0</td>
    </tr>
    <tr>
      <th>7</th>
      <td>MA</td>
      <td>6</td>
      <td>-5.4483</td>
      <td>-44.2948</td>
      <td>3</td>
    </tr>
    <tr>
      <th>8</th>
      <td>MG</td>
      <td>4006</td>
      <td>-19.9167</td>
      <td>-43.9333</td>
      <td>0</td>
    </tr>
    <tr>
      <th>9</th>
      <td>MS</td>
      <td>34</td>
      <td>-20.9037</td>
      <td>-54.9081</td>
      <td>0</td>
    </tr>
    <tr>
      <th>10</th>
      <td>MT</td>
      <td>4</td>
      <td>-12.5755</td>
      <td>-55.7081</td>
      <td>2</td>
    </tr>
    <tr>
      <th>11</th>
      <td>PA</td>
      <td>30</td>
      <td>-2.8278</td>
      <td>-53.2193</td>
      <td>2</td>
    </tr>
    <tr>
      <th>12</th>
      <td>PB</td>
      <td>214</td>
      <td>-6.8825</td>
      <td>-35.2042</td>
      <td>3</td>
    </tr>
    <tr>
      <th>13</th>
      <td>PE</td>
      <td>2817</td>
      <td>-8.0543</td>
      <td>-35.2042</td>
      <td>3</td>
    </tr>
    <tr>
      <th>14</th>
      <td>PI</td>
      <td>276</td>
      <td>-5.0901</td>
      <td>-42.8153</td>
      <td>3</td>
    </tr>
    <tr>
      <th>15</th>
      <td>PR</td>
      <td>624</td>
      <td>-25.4278</td>
      <td>-51.9253</td>
      <td>0</td>
    </tr>
    <tr>
      <th>16</th>
      <td>RJ</td>
      <td>808</td>
      <td>-22.9083</td>
      <td>-43.1828</td>
      <td>0</td>
    </tr>
    <tr>
      <th>17</th>
      <td>RN</td>
      <td>273</td>
      <td>-5.8142</td>
      <td>-35.2042</td>
      <td>3</td>
    </tr>
    <tr>
      <th>18</th>
      <td>RS</td>
      <td>312</td>
      <td>-30.0333</td>
      <td>-51.2167</td>
      <td>0</td>
    </tr>
    <tr>
      <th>19</th>
      <td>SC</td>
      <td>1298</td>
      <td>-27.5950</td>
      <td>-48.5490</td>
      <td>0</td>
    </tr>
    <tr>
      <th>20</th>
      <td>SE</td>
      <td>1630</td>
      <td>-10.8925</td>
      <td>-37.0833</td>
      <td>3</td>
    </tr>
    <tr>
      <th>21</th>
      <td>SP</td>
      <td>158240</td>
      <td>-23.5505</td>
      <td>-46.6333</td>
      <td>1</td>
    </tr>
    <tr>
      <th>22</th>
      <td>TO</td>
      <td>43</td>
      <td>-9.5378</td>
      <td>-48.3328</td>
      <td>2</td>
    </tr>
  </tbody>
</table>
</div>

The clustering result is saved in a CSV file and the processed data is loaded for verification and analysis. By loading the data, we ensure the consistency of the results before moving forward.

### 8. Logarithmic Transformation of Duplicates
```python
df['log_total_duplicatas'] = np.log(df['total_duplicatas'] + 1)
```
A logarithmic transformation is applied to reduce the influence of extreme values. This improves the interpretation and visualization of the data.

### 9. Creation of Interactive Map
```python
m = folium.Map(location=[-14.235, -51.925], zoom_start=4)
marker_cluster = MarkerCluster().add_to(m)

for idx, row in df.iterrows():
    folium.CircleMarker(
        location=[row['latitude'], row['longitude']],
        radius=row['log_total_duplicatas'],
        color='blue',
        fill=True,
        fill_opacity=0.7,
    ).add_to(marker_cluster)
```

https://github.com/user-attachments/assets/260d5835-9d7c-4236-a14b-6a08d94be275

We created an interactive map with markers representing states and information about duplicates. This way, we have an intuitive and interactive geographical visualization.

### 10. 3D Chart

```python
fig = px.scatter_3d(df, x='latitude', y='longitude', z='total_duplicatas', color='Cluster', 
                    title="Distribuição de Duplicatas por Estado", 
                    labels={'latitude': 'Latitude', 'longitude': 'Longitude', 'total_duplicatas': 'Total de Duplicatas'})
fig.show()
```

https://github.com/user-attachments/assets/c430c452-5e6f-4301-b7c4-7db9f1003b1a


The code snippet above creates an interactive 3D chart using the Plotly library to visualize the distribution of duplicates by state, considering the dimensions of latitude, longitude, and the total number of duplicates. The goal is to intuitively identify patterns or clusters in the data.


---

## Insights Generated

### 1. Geographical Distribution of Toll Payment Stations
The K-Means algorithm enables a clear visualization of regions with higher or lower concentrations of toll payment stations. Cluster analysis can reveal geographic areas with high or low station density, helping identify opportunities to expand services or optimize existing coverage.

### 2. Correlation with Transaction Volume
Segmenting states into clusters can be correlated with the volume of transactions generated or processed in each region. This helps identify which states or groups of states have higher demand, optimizing resource allocation in areas with the greatest need.

### 3. Regional Operational Efficiency
Clustering can also reveal efficiency patterns in payment processes across different states. It is possible to identify clusters of states with higher or lower efficiency, highlighting areas needing operational or technological improvements.

### 4. Analysis of Expansion or Reduction Trends
By analyzing clusters over time, trends in the growth or reduction of toll payment stations in different states can be identified. This provides insights into how the market is expanding or contracting and can be used to adjust marketing and expansion strategies.

### 5. Market Segmentation for Strategies
With clustering, the market can be segmented more effectively, identifying groups of states with similar behaviors. This enables the creation of more targeted and personalized marketing and sales strategies for different regions, improving campaign effectiveness.

***

# Analysis of Possible Fraud through Historical Average of Previous Values

The purpose of this algorithm is to check the past average value of each document belonging to the client with the same document. Thus creating an average with a 20% margin of higher or lower value.

If the value deviates from the usual pattern, a Boolean flag will be inserted, indicating possible fraud.

The first step is to check if there is already a value registered in the unstructured database and save these values for future use.

   ```python
   duplicatas_sacado = [
       s.get('cessionaria_sacado_duplicadas_valor')
       for cessionaria in assignee_collection.find({})
       for s in cessionaria.get('cessionaria_sacado', [])
       if s.get('cessionaria_sacado_cnpj') == cessionaria_sacado_cnpj
   ]
   duplicatas_sacado = [value for value in duplicatas_sacado if isinstance(value, (int, float))]
 ```

Then the average is calculated with a variation of 20%

```python
is_fraud = False
if duplicatas_sacado:
    average_values = sum(duplicatas_sacado) / len(duplicatas_sacado)
    lower_limit = average_values * 0.8
    upper_limit = average_values * 1.2
    is_fraud = not (lower_limit <= duplicates_value <= upper_limit)
 ```

At the same time as the average is calculated, it is checked whether the value deviates from the usual pattern and, if so, a flag is set.

Then a dictionary is created taking into account the boolean value that has just been defined

```python
# Cria o dicionário do sacado
    sacado_data = {
        'cessionaria_sacado_id': sacado['cessionaria_sacado_id'],
        'cessionaria_sacado_cnpj': str(sacado['cessionaria_sacado_cnpj']),
        'cessionaria_sacado_score': sacado['cessionaria_sacado_score'],
        'cessionaria_sacado_duplicadas_data_inicial': duplicada_data_inicial,
        'cessionaria_sacado_duplicadas_data_final': duplicada_data_final,
        'cessionaria_sacado_duplicata_status': sacado['cessionaria_sacado_duplicata_status'],
        'cessionaria_sacado_nome': sacado['cessionaria_sacado_nome'],
        'cessionaria_sacado_contato': sacado.get('cessionaria_sacado_contato'),
        'cessionaria_sacado_email': sacado.get('cessionaria_sacado_email'),
        'cessionaria_sacado_data_pagamento': data_pagamento,
        'cessionaria_sacado_duplicadas_valor': sacado['cessionaria_sacado_duplicadas_valor'],
        'cessionaria_sacado_chance_fraude': is_fraude
        }
```

***


<p align="center">
    <a href="#table-of-contents">Back to top</a>
</p>
