"""
Customer Churn Prediction - Minor Project
Intern: Souradeep Mukherjee
Company: Naviotech Solution
Algorithm: Random Forest Classifier
Dataset: Telcom Customer Churn (Kaggle)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:\n", df.head())
print("\nChurn Count:\n", df['Churn'].value_counts())

# 2. Data Cleaning
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)
df.drop(columns=['customerID'], inplace=True)

# 3. Target Encoding: Yes=1, No=0
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 4. One-Hot Encoding for categorical columns
df = pd.get_dummies(df, drop_first=True)

# 5. Features and Target
X = df.drop(columns=['Churn'])
y = df['Churn']

# 6. Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# 7. Model Training
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 8. Prediction and Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "="*50)
print(f"MODEL ACCURACY: {accuracy * 100:.2f}%")
print("="*50)
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 9. Confusion Matrix Graph
plt.figure(figsize=(6, 5))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Churn', 'Churn'], yticklabels=['Not Churn', 'Churn'])
plt.title('Confusion Matrix - Customer Churn Prediction')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix_churn.png')
plt.show()

# 10. Top 10 Important Features Graph
importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(10, 6))
importance.plot(kind='barh', color='teal')
plt.title('Top 10 Features Affecting Customer Churn')
plt.xlabel('Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance_churn.png')
plt.show()

# 11. Save Model
with open('churn_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\nModel saved as churn_model.pkl")
print("Project Completed Successfully!")
