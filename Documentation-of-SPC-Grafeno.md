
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


***

### Count of Services by State

This code snippet counts the number of services by state using the `sigla_estado` column.

```python
qtd_estado_services = df.query('kind == "services"')['sigla_estado'].value_counts().head()
```

<table align="center"> 
  <tr> 
    <td> 
      <img src="https://github.com/user-attachments/assets/14068310-34f0-43ba-83ab-99b6538bd597" alt="Imagem" width="500"> 
    </td> 
    <td> 
      <table> 
        <tr> 
          <th>State (sigla_estado)</th> 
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
      <strong>Cancelados</strong><br>
      <table>
        <tr>
          <th>State (sigla_estado)</th>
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
      <strong>Finalizados</strong><br>
      <table>
        <tr>
          <th>State (sigla_estado)</th>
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
      <strong>Ativos</strong><br>
      <table>
        <tr>
          <th>State (sigla_estado)</th>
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
      <strong>Cancelados</strong><br>
      <img src="https://github.com/user-attachments/assets/04a98867-1591-404e-96c5-820d40859489" alt="Cancelados" width="500">
    </td>
    <td align="center">
      <strong>Finalizados</strong><br>
      <img src="https://github.com/user-attachments/assets/75994620-7c14-4742-8838-be8475a819b9" alt="Finalizados" width="500">
    </td>
    <td align="center">
      <strong>Ativos</strong><br>
      <img src="https://github.com/user-attachments/assets/37633db8-2998-459e-82b1-e27293bc3183" alt="Ativos" width="500">
    </td>
  </tr>
</table>

Count and percentage of states with the most canceled, finished, and active transactions from the kind services.

***
