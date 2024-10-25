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


<p align="center">
    <a href="#table-of-contents">Back to top</a>
</p>


