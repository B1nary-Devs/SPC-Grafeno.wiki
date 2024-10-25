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
  - [Data Processing](#Data-Processing)
  - [Duplicate Classification Algorithm](#Duplicate-Classification-Algorithm)
  - [Score Calculation](#Score-Calculation)
    - [Score with Categorized Total Monetary Value](#Score-with-Categorized-Total-Monetary-Value)
    - [Regression Model with Categorized Monetary Value Score](#Regression-Model-with-Categorized-Monetary-Value-Score)
      - [Conclusion]()
    - [Score with Normalized Total Monetary Value](#Score-with-Normalized-Total-Monetary-Value)
    - [Conclusion](#Conclusion)
    - []()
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












<p align="center">
    <a href="#table-of-contents">Back to top</a>
</p>


