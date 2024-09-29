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


# Project Overview

This semester's challenge involves working with a provided dataset, focusing on transforming raw data into useful information and valuable insights for machine learning training.

## Data Processing

The first step of the project was to perform data preprocessing. This included tasks such as cleaning inconsistent values, filling in missing data, and normalizing formats. Proper data processing was crucial to ensure that subsequent analyses were accurate and reliable.

## Exploration and Insights Generation

After preprocessing, the dataset was thoroughly explored. During this phase, we used data analysis to identify patterns, trends, and correlations that could provide relevant insights. These insights are essential for guiding decision-making and opening up new opportunities for improvement and innovation.

---

At the beginning of the analysis, it was identified that there was a column named `payment_place` in the `.csv` file `asset_trade_bills`, which is meant to show the location of transactions. This column contained various data, such as addresses, cities, or states. To improve understanding, we decided to preprocess this column, standardizing it to show only the state information.

As a result of this preprocessing, it was identified that each participant could have transactions in different states. The table below shows the number of transactions per state for each participant.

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

The table below summarizes the results of the fraud detection analysis:

| sigla_estado | estado_frequente | estado_atual | distancia      | is_fraud |
|--------------|-------------------|--------------|----------------|----------|
| SP           | SP                | SP           | 0.000000       | 0        |
| SP           | SP                | SP           | 0.000000       | 0        |
| SP           | SP                | SP           | 0.000000       | 0        |
| SP           | SP                | SC           | 487.625352     | 1        |


