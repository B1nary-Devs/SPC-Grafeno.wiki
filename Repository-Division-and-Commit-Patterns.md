# Table of Contents

- [Repository Division](#repository-division)
  - [SPC - AI Repository](#spc---ai-repository)
  - [SPC - BACK](#spc---back)
  - [SPC - Front](#spc---front)
- [Branches](#branches)
  - [Merge process](#merge-process)
  - [Commit pattern](#commit-pattern)
  - [Commit structure](#commit-structure)
  - [Branch and tag cleanup](#branch-and-tag-cleanup)
- [Data modeling](#data-modeling)
  - [User and Termo](#user-and-termo)


***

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

# Branches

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

# Data modeling

## User and Termo

![image](https://github.com/user-attachments/assets/7953f32c-5139-4932-a360-fd0febc4c02d)


***

<p align="center">
    <a href="#table-of-contents">Back to top</a>
</p>