# Repository Division

## SPC - AI Repository

The SPC-AI repository was created to separate the code related to AI and the ETL processes specifically for AI purposes, given our need for advanced data processing using Python.

Within the SPC-AI repository, you will find two main branches: "main" and "dev".

The "main" branch is intended to hold all the stable code of the project.

Meanwhile, the "dev" branch is used to integrate the different task branches, which are created for each new activity and then closed upon completion.

## SPC - BACK

The SPC-BACK repository was created to manage the backend codebase, which includes the REST API developed with Flask and our MongoDB database.

Within the SPC-BACK repository, you will find two main branches: "main" and "dev".

The "main" branch is intended to store all stable and production-ready code of the project.

Meanwhile, the "dev" branch is used to integrate various task branches, which are created for each new feature or fix and then closed upon successful completion.

## SPC - Front
The SPC-Front repository was created to manage the codebase for our frontend, which is developed using React.

Within the SPC-Front repository, you will find two main branches: "main" and "dev".

The "main" branch is intended to store all stable and production-ready code for the project.

Meanwhile, the "dev" branch is used to integrate different task branches, which are created for each new feature or improvement and then closed upon successful completion.

## Branches

![image](https://github.com/user-attachments/assets/239ea81f-4f75-43cc-92c8-04ac7934a981)

## Merge process

![image](https://github.com/user-attachments/assets/d5921a4b-9820-49cd-8be2-5bf4992fa1eb)

## Commit pattern

* Commits should be made in a standardized format as follows: [action taken, e.g., feat, fix] - [task identifier, e.g., BT-70] - [description, e.g., "development of the login screen"].

## Commit structure

![image](https://github.com/user-attachments/assets/347cb69e-6179-4b55-9cc2-bb44c00855aa)

## Branch and tag cleanup

* After the end of each sprint, feature branches are removed to keep the repository structure clean and organized.

* Tags are used to mark each Sprint.

## Data modeling

### User and Termo

![image](https://github.com/user-attachments/assets/7953f32c-5139-4932-a360-fd0febc4c02d)


***


# Project Overview

This semester's challenge involves working with a provided dataset, focusing on transforming raw data into useful information and valuable insights for machine learning training.


## Data Processing

The first step of the project was to perform data preprocessing. This included tasks such as cleaning inconsistent values, filling in missing data, and normalizing formats. Proper data processing was crucial to ensure that subsequent analyses were accurate and reliable.

At the beginning of the analysis, it was identified that there was a column named `payment_place` in the `.csv` file `asset_trade_bills`, which is meant to show the location of transactions. This column contained various data, such as addresses, cities, or states. To improve understanding, we decided to preprocess this column, standardizing it to show only the state information.

As a result of this preprocessing, it was identified that each participant could have transactions in different states.

| participant_id (ex)                     | AL | AM | BA | CE | ES | GO | MA | MG | PA |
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

| sigla_estado | estado_frequente | estado_atual | distancia      | is_fraud |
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
| 2024-07-04            | 7     | July     |
| 2024-07-20            | 7     | July     |
| 2024-06-08            | 6     | June     |
| 2024-06-13            | 6     | June     |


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

| Period     | Finished | Active  | Canceled |
|------------|----------|---------|----------|
| August     | 208      | 111705  | 42627    |
| May        | 105      | 7671    | 30       |
| June       | 41       | 5213    | 20       |
| July       | 28       | 3027    | 89       |
| April      | 17       | 2797    | 42       |
| September  | 10       | 1595    | 278      |
| January    | 12       | 1351    | 16       |
| February   | 9        | 1277    | 41       |
| October    | 8        | 971     | 138      |
| December   | 5        | 220     | 27       |
| November   | 4        | 350     | 63       |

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
      <img src="https://github.com/user-attachments/assets/ed9f2b9f-16bd-4217-a021-7f6fedf071fd" alt="Imagem" width="500">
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
      <img src="https://github.com/user-attachments/assets/8b9371eb-2675-4371-92e4-ecce07b00207" alt="Imagem" width="500">
    </td>
    <td>
      <table style="width: 300px;">
        <tr>
          <th>State (sigla_estado)</th>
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
      <strong>Cancelados</strong><br>
      <table>
        <tr>
          <th>State (sigla_estado)</th>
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
      <strong>Finalizados</strong><br>
      <table>
        <tr>
          <th>State (sigla_estado)</th>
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
      <strong>Ativos</strong><br>
      <table>
        <tr>
          <th>State (sigla_estado)</th>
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
      <strong>Cancelados</strong><br>
      <img src="https://github.com/user-attachments/assets/c556b3af-5c74-4687-9c92-a68a165547ba" alt="Cancelados" width="500">
    </td>
    <td align="center">
      <strong>Finalizados</strong><br>
      <img src="https://github.com/user-attachments/assets/f40acd63-733f-4a2c-afb8-38cf0e483d51" alt="Finalizados" width="500">
    </td>
    <td align="center">
      <strong>Ativos</strong><br>
      <img src="https://github.com/user-attachments/assets/aa9e15b8-5d8a-4c6f-a47a-4b50e00a71fd" alt="Ativos" width="500">
    </td>
  </tr>
</table>

Count and percentage of states with the most canceled, finished, and active transactions from the kind goods




