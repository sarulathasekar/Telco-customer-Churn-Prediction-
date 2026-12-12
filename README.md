Customer Churn Prediction

 1. Project Introduction

Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a telecommunications company or continue using its services.

The main objective of this project is to identify customers who are likely to discontinue their subscriptions. By predicting customer churn, companies can understand customer behavior, identify potential customer losses, and take preventive actions to improve customer retention.

2. Programming Language and Tools Used

The following programming languages, libraries, and tools were used:
- Python

Python Libraries
- Pandas – Data manipulation and analysis.
- NumPy – Numerical operations.
- Scikit-learn – Machine Learning model development and evaluation.
- Imbalanced-learn – Handling imbalanced datasets using SMOTE.
- Matplotlib – Data visualization.

Tools:
- Visual Studio Code – Writing and executing Python code.
- Power BI – Creating interactive dashboards and visualizing customer churn insights.

3. Installation and Execution

Step 1: Install Python

Download and install Python from the official website:

https://www.python.org/downloads/

Step 2: Install Required Libraries

Open the terminal in Visual Studio Code and execute:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib
```

Step 3: Download the Dataset

Download the IBM Telco Customer Churn dataset and place the CSV file in your project folder.

Step 4: Run the Project

Open the project folder in Visual Studio Code and execute:

```bash
python day1_test.py
```
 4. Dataset Description and Results

Dataset Description

This project uses the IBM Telco Customer Churn dataset.

- Total records: 7,043 customers.
- Total original columns: 21.
- Target variable: Churn.
- Churn categories: Yes and No.

The dataset contains customer information such as:
- Gender and senior citizen status.
- Tenure and contract type.
- Internet and phone services.
- Monthly and total charges.
- Payment methods.
- Customer churn status.
  
### Dataset Download

This project uses the IBM Telco Customer Churn sample dataset.

- Dataset Source: IBM
- Total Records: 7,043
- Total Columns:21
- Format: CSV

Download Dataset:[IBM Telco Customer Churn Dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)

Download the CSV file and place it in the project folder before running the Python code.


Machine Learning Models

The following models were developed and evaluated:

1. Logistic Regression.
2. Random Forest Classifier.
3. Tuned Random Forest Classifier.

SMOTE (Synthetic Minority Over-sampling Technique) was also used to address the imbalance between churned and retained customers.

Project Results

The initial Logistic Regression model achieved approximately 80.70% accuracy

The final Logistic Regression evaluation also showed:
- Precision: 65%
- Recall: 56%
- F1-score: 60%
- ROC-AUC: 0.841

These results demonstrate the model's ability to identify customer churn patterns.

Project Outcome

The project demonstrates how Machine Learning can be used to predict customer churn and how Power BI can help visualize customer behavior through interactive dashboards.

**Project Type:** Individual Mini Project  
**Domain:** Machine Learning and Data Analytics
