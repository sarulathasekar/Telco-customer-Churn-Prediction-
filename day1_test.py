
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve, auc , roc_auc_score
from sklearn.metrics import precision_score, recall_score, f1_score
import joblib

# Load the customer dataset
data = pd.read_csv("data/Telco-Customer-Churn.csv")

# Display first five customer records
print("\nFIRST FIVE CUSTOMER RECORDS")
print(data.head())

# Display dataset size
print("\nDATASET SIZE")
print(data.shape)

# Display column names
print("\nCOLUMN NAMES")
print(data.columns.tolist())

# Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

print("\nCustomer dataset loaded successfully!")

# CUSTOMER CHURN ANALYSIS

print("\nCUSTOMER CHURN COUNT")

print(data["Churn"].value_counts())

print("\nCUSTOMER CHURN PERCENTAGE")

print(data["Churn"].value_counts(normalize=True) * 100)

print("\nCUSTOMER INFORMATION")

print(data.info())

print("\nDUPLICATE RECORDS")

print(data.duplicated().sum())

# DAY 2 - DATA CLEANING

print("\nTOTAL CHARGES DATA TYPE")

print(data["TotalCharges"].dtype)

print("\nEMPTY TOTAL CHARGES")

print((data["TotalCharges"].str.strip() == "").sum())

# DAY 2 - DATA CLEANING

# Convert TotalCharges into numeric
data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

# Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Check TotalCharges data type
print("\nTOTAL CHARGES DATA TYPE")
print(data["TotalCharges"].dtype)

# Handle missing values

# Fill missing TotalCharges with median
data["TotalCharges"] = data["TotalCharges"].fillna(
    data["TotalCharges"].median()
)

# Check missing values again
print("\nMISSING VALUES AFTER CLEANING")
print(data.isnull().sum())

print("\nTOTAL MISSING VALUES")
print(data.isnull().sum().sum())

# DAY 2 - EXPLORATORY DATA ANALYSIS

print("\nDATASET OVERVIEW")

# Check number of rows and columns
print("Dataset Shape:", data.shape)

# Check all column names
print("\nDATASET COLUMNS")
print(data.columns.tolist())

# STEP 2 - STATISTICAL ANALYSIS

print("\nSTATISTICAL SUMMARY")

print(data.describe())

# STEP 3 - GENDER ANALYSIS

print("\nCUSTOMER GENDER COUNT")

print(data["gender"].value_counts())

# STEP 4 - CUSTOMER CHURN ANALYSIS

print("\nCUSTOMER CHURN COUNT")

print(data["Churn"].value_counts())

print("\nCUSTOMER CHURN PERCENTAGE")

print(data["Churn"].value_counts(normalize=True) * 100)

# Day 2 - Gender-wise Customer Churn Analysis

import pandas as pd
import matplotlib.pyplot as plt

# Gender-wise churn count
gender_churn = pd.crosstab(data['gender'], data['Churn'])
print("Gender-wise Customer Churn:")
print(gender_churn)

# Calculate churn percentage
gender_percentage = pd.crosstab(
    data['gender'],
    data['Churn'],
    normalize='index'
) * 100

print("\nGender-wise Churn Percentage:")
print(gender_percentage)

# Visualize the result
gender_churn.plot(kind='bar', figsize=(7, 5))

plt.title("Gender-wise Customer Churn")
plt.xlabel("Gender")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.legend(title="Churn")
plt.tight_layout()
plt.show()

# Day 2 - Senior Citizen-wise Churn Analysis

# Count customer churn by senior citizen status
senior_churn = pd.crosstab(
    data['SeniorCitizen'],
    data['Churn']
)

print("\nSenior Citizen-wise Customer Churn:")
print(senior_churn)

# Calculate churn percentage
senior_percentage = pd.crosstab(
    data['SeniorCitizen'],
    data['Churn'],
    normalize='index'
) * 100

print("\nSenior Citizen-wise Churn Percentage:")
print(senior_percentage)

# Visualize the result
senior_churn.plot(kind='bar', figsize=(7, 5))

plt.title("Senior Citizen-wise Customer Churn")
plt.xlabel("Senior Citizen (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.legend(title="Churn")
plt.tight_layout()
plt.show()

# Day 2 - Contract-wise Customer Churn Analysis

# Count customer churn by contract type
contract_churn = pd.crosstab(
    data['Contract'],
    data['Churn']
)

print("\nContract-wise Customer Churn:")
print(contract_churn)

# Calculate churn percentage
contract_percentage = pd.crosstab(
    data['Contract'],
    data['Churn'],
    normalize='index'
) * 100

print("\nContract-wise Churn Percentage:")
print(contract_percentage)

# Visualize the result
contract_churn.plot(kind='bar', figsize=(8, 5))

plt.title("Contract-wise Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.legend(title="Churn")
plt.tight_layout()
plt.show()

print("\nDataset Information:")
print(data.info())

print("\nDataset Shape:")
print(data.shape)

print("\nFirst 5 Rows:")
print(data.head())

# Day 3 - Data Preparation

# Remove customer ID column
data = data.drop('customerID', axis=1)

# Convert TotalCharges into numeric format
import pandas as pd

data['TotalCharges'] = pd.to_numeric(
    data['TotalCharges'], errors='coerce'
)

# Remove missing values
data = data.dropna()

print("\nAfter Data Cleaning:")
print(data.shape)

print("\nMissing Values:")
print(data.isnull().sum())

# Separate input and output

X = data.drop('Churn', axis=1)
y = data['Churn']

print("\nInput Data Shape:")
print(X.shape)

print("\nOutput Data Shape:")
print(y.shape)

print("\nChurn Values:")
print(y.value_counts())

# Convert categorical data into numerical data

X = pd.get_dummies(X, drop_first=True, dtype=int)

print("\nAfter Encoding:")
print(X.shape)

print("\nFirst 5 Rows:")
print(X.head())

# Split data into training and testing

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Target Shape:")
print(y_train.shape)

print("\nTesting Target Shape:")
print(y_test.shape)


# Logistic Regression with Feature Scaling

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Scale the input data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create model
model = LogisticRegression(max_iter=2000)

# Train model
model.fit(X_train_scaled, y_train)

print("\nLogistic Regression Model Trained Successfully!")
# Make predictions

y_pred = model.predict(X_test_scaled)

print("\nActual Churn Values:")
print(y_test.head(10).values)

print("\nPredicted Churn Values:")
print(y_pred[:10])
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Display confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()
plt.title("Customer Churn Confusion Matrix")
plt.show()
from sklearn.metrics import classification_report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\n CUSTOMER CHURN PREDICTION")
print("--------------------------------")
print("Model: Logistic Regression")
print("Accuracy: 80.70%")
print("Model Evaluation Completed Successfully!")

# Day 4 - Correct Model Evaluation

from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# Predict using scaled testing data
y_pred = model.predict(X_test_scaled)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))



from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Current Model Accuracy:", accuracy * 100, "%")

print("Total Test Samples:", len(y_test))
print("Total Predictions:", len(y_pred))

print("Correct Predictions:",
      (y_test == y_pred).sum())

print("Accuracy:", accuracy_score(y_test, y_pred) * 100)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Model Score:",
      model.score(X_test_scaled, y_test))

print("Prediction Accuracy:",
      accuracy_score(y_test, y_pred))

print("Prediction Counts:")
print("Predicted No Churn:", (y_pred == 0).sum())
print("Predicted Churn:", (y_pred == 1).sum())

import numpy as np

print("Actual Target Labels:")
print(np.unique(y_test, return_counts=True))

print("Predicted Target Labels:")
print(np.unique(y_pred, return_counts=True))

# Day 5 - Step 2: Check Class Imbalance

print("\nChecking class imbalance...")

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTraining target percentage:")
print(y_train.value_counts(normalize=True) * 100)

# Day 5 - Step 3: Apply SMOTE

from imblearn.over_sampling import SMOTE

print("\nApplying SMOTE...")

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train, y_train
)

print("\nBefore SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

print("\nSMOTE applied successfully!")

# Day 5 - Step 4: Random Forest Model

from sklearn.ensemble import RandomForestClassifier

print("\nTraining Random Forest Model...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train_smote, y_train_smote)

print("\nRandom Forest model trained successfully!")
# Day 5 - Step 5: Random Forest Evaluation

from sklearn.metrics import accuracy_score, classification_report

rf_model.fit(X_train_smote, y_train_smote)

y_pred_rf = rf_model.predict(X_test)

# Random Forest Confusion Matrix
rf_cm = confusion_matrix(y_test, y_pred_rf)

# Compare Both Confusion Matrices

plt.figure(figsize=(12,5))

# Logistic Regression
plt.subplot(1,2,1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

# Random Forest
plt.subplot(1,2,2)
sns.heatmap(rf_cm, annot=True, fmt='d', cmap='Greens')
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()


plt.figure(figsize=(6,4))
sns.heatmap(rf_cm, annot=True, fmt='d', cmap='Greens')
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("\nRandom Forest Model Accuracy:", rf_accuracy * 100)

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred_rf))
print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))
print("\nRandom Forest evaluation completed successfully!") 
# Day 5 - Step 6: Model Comparison

print("\n----- MODEL COMPARISON -----")

print("Logistic Regression Accuracy:", accuracy * 100)

print("Random Forest Accuracy:", rf_accuracy * 100)

if accuracy > rf_accuracy:
    print("\nLogistic Regression performs better!")
elif rf_accuracy > accuracy:
    print("\nRandom Forest performs better!")
else:
    print("\nBoth models have equal accuracy!")

print("\nModel comparison completed successfully!")
# Day 6 - Step 1: Check Class Imbalance

print("\n----- CLASS DISTRIBUTION -----")

print("Original Churn Distribution:")
print(y.value_counts())

print("\nChurn Percentage:")
print(y.value_counts(normalize=True) * 100)

print("\nClass distribution checked successfully!")
# Day 6 - Step 2: Apply SMOTE

from imblearn.over_sampling import SMOTE

print("\n----- APPLYING SMOTE -----")

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train, y_train
)

print("Before SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

print("\nTraining data before SMOTE:", X_train.shape)
print("Training data after SMOTE:", X_train_smote.shape)

print("\nSMOTE applied successfully!")
# Day 6 - Step 3: Train Logistic Regression with SMOTE

from sklearn.linear_model import LogisticRegression

lr_model_smote = LogisticRegression(max_iter=1000)

lr_model_smote.fit(X_train_smote, y_train_smote)

print("\nLogistic Regression trained with SMOTE successfully!")
# Day 7 - Step 1: Random Forest Hyperparameter Tuning

from sklearn.model_selection import RandomizedSearchCV

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}
rf_random = RandomizedSearchCV(
    estimator=rf_model,
    param_distributions=param_grid,
    n_iter=10,
    cv=3,
    verbose=2,
    random_state=42,
    n_jobs=-1
)
rf_random.fit(X_train_smote, y_train_smote)

print("Best Parameters:", rf_random.best_params_)
print("Best Accuracy:", rf_random.best_score_)
# Day 7 - Step 2: Build Tuned Random Forest Model

best_rf_model = rf_random.best_estimator_

print("Tuned Random Forest Model Created Successfully!")
# Day 7 - Step 3: Evaluate Tuned Random Forest Model

y_pred_tuned_rf = best_rf_model.predict(X_test)

from sklearn.metrics import accuracy_score, classification_report

tuned_rf_accuracy = accuracy_score(y_test, y_pred_tuned_rf)

print("Tuned Random Forest Accuracy:", tuned_rf_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_tuned_rf))
model_comparison = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest'],
    'Accuracy': [
        accuracy_score(y_test, y_pred),
        accuracy_score(y_test, y_pred_rf)
    ]
})

print("\nMODEL PERFORMANCE COMPARISON")
print(model_comparison)
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))

plt.bar(
    model_comparison['Model'],
    model_comparison['Accuracy']
)

plt.title('Model Accuracy Comparison')
plt.xlabel('Models')
plt.ylabel('Accuracy')
plt.ylim(0, 1)

plt.show()
# Day 9 - Step: ROC Curve for Logistic Regression

y_prob_lr = model.predict_proba(X_test_scaled)[:, 1]

fpr_lr, tpr_lr, thresholds_lr = roc_curve(y_test, y_prob_lr, pos_label='Yes')

roc_auc_lr = auc(fpr_lr, tpr_lr)

print("Logistic Regression AUC:", roc_auc_lr)
print("Model Classes:", model.classes_)
# Plot ROC Curve for Logistic Regression

plt.figure(figsize=(8, 6))

plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {roc_auc_lr:.2f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve - Logistic Regression")

plt.legend()
plt.grid()

plt.show()
# Calculate ROC values for Random Forest

y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

fpr_rf, tpr_rf, thresholds_rf = roc_curve(y_test, y_prob_rf, pos_label='Yes')

roc_auc_rf = auc(fpr_rf, tpr_rf)
# Compare ROC Curves of Both Models

plt.figure(figsize=(8, 6))

plt.plot(fpr_lr, tpr_lr,
         label=f'Logistic Regression (AUC = {roc_auc_lr:.2f})')

plt.plot(fpr_rf, tpr_rf,
         label=f'Random Forest (AUC = {roc_auc_rf:.2f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve Comparison")

plt.legend()
plt.grid()

plt.show()
print("Logistic Regression Classes:", model.classes_)

y_prob_lr = model.predict_proba(X_test)[:, 1]

fpr_lr, tpr_lr, thresholds_lr = roc_curve(
    y_test, y_prob_lr, pos_label='Yes'
)

roc_auc_lr = auc(fpr_lr, tpr_lr)

print("Corrected Logistic Regression AUC:", roc_auc_lr)
y_prob_lr = model.predict_proba(X_test_scaled)[:, 1]

roc_auc_lr = roc_auc_score(
    y_test, y_prob_lr, labels=['No', 'Yes']
)
# Final Model Performance Comparison

# Logistic Regression
lr_accuracy = accuracy_score(y_test, y_pred)
lr_precision = precision_score(y_test, y_pred, pos_label='Yes')
lr_recall = recall_score(y_test, y_pred, pos_label='Yes')
lr_f1 = f1_score(y_test, y_pred, pos_label='Yes')

# Random Forest
rf_accuracy = accuracy_score(y_test, y_pred_rf)
rf_precision = precision_score(y_test, y_pred_rf, pos_label='Yes')
rf_recall = recall_score(y_test, y_pred_rf, pos_label='Yes')
rf_f1 = f1_score(y_test, y_pred_rf, pos_label='Yes')

# Create comparison table
model_comparison = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC'],
    'Logistic Regression': [
        lr_accuracy, lr_precision, lr_recall, lr_f1, roc_auc_lr
    ],
    'Random Forest': [
        rf_accuracy, rf_precision, rf_recall, rf_f1, roc_auc_rf
    ]
})

print("\nFINAL MODEL PERFORMANCE COMPARISON")
print(model_comparison)
# Visual Comparison of Model Performance

metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']

lr_scores = [
    lr_accuracy,
    lr_precision,
    lr_recall,
    lr_f1,
    roc_auc_lr
]

rf_scores = [
    rf_accuracy,
    rf_precision,
    rf_recall,
    rf_f1,
    roc_auc_rf
]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(x - width/2, lr_scores, width,
        label='Logistic Regression')

plt.bar(x + width/2, rf_scores, width,
        label='Random Forest')

plt.xlabel('Evaluation Metrics')
plt.ylabel('Score')
plt.title('Model Performance Comparison')

plt.xticks(x, metrics)
plt.ylim(0, 1)

plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.show()
# Day 10 - Step 1: Select Best Model

best_model = model

print("Best Model Selected: Logistic Regression")
# Day 10 - Step 2: Save Best Model

joblib.dump(best_model, "best_churn_model.pkl")
# Save the feature scaler

joblib.dump(scaler, "churn_scaler.pkl")

print("Scaler saved successfully!")

print("Best model saved successfully!")
# Day 10 - Step 3: Load Saved Model

loaded_model = joblib.load("best_churn_model.pkl")
loaded_scaler = joblib.load("churn_scaler.pkl")

print("Saved scaler loaded successfully!")

print("Saved model loaded successfully!")
# Day 10 - Step 4: Test Loaded Model

# Transform test data using the loaded scaler

X_test_scaled_loaded = loaded_scaler.transform(X_test)

# Predict using the loaded model

loaded_predictions = loaded_model.predict(X_test_scaled_loaded)

print("Predictions using loaded model:")
print(loaded_predictions[:10])
# Day 10 - Step 5: Check Prediction Counts

print("Prediction Counts:")
print(pd.Series(loaded_predictions).value_counts())
# Day 10 - Step 6: Verify Saved Model

original_predictions = best_model.predict(X_test)

print("Are both predictions identical?")
print((original_predictions == loaded_predictions).all())
# Day 10 - Step 7: Final Model Accuracy

loaded_accuracy = accuracy_score(y_test, loaded_predictions)

print("Final Loaded Model Accuracy:", loaded_accuracy)
print("Final Loaded Model Accuracy (%):", loaded_accuracy * 100)
# Day 10 - Step 8: Compare Model Accuracy

print("Original Logistic Regression Accuracy:")
print(accuracy_score(y_test, y_pred) * 100)

print("\nLoaded Model Accuracy:")
print(accuracy_score(y_test, loaded_predictions) * 100)

print("\nModel Classes:")
print(loaded_model.classes_)
# Check Model Identity

print("Original Model:", model)
print("Best Model:", best_model)
print("Loaded Model:", loaded_model)

print("Are model and best_model identical?")
print(model is best_model)
# Day 10 - Debug Prediction Comparison

print("Original predictions (first 10):")
print(y_pred[:10])

print("\nLoaded predictions (first 10):")
print(loaded_predictions[:10])

print("\nAre predictions identical?")
print((y_pred == loaded_predictions).all())