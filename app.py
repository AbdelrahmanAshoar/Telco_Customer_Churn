# Customer Churn Prediction Project
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

### Load the dataset
df = pd.read_csv("./Telco_Customer_Churn.csv")

### data exploration

print(df.head())
print(df.info())
print("\n==================================================================\n")

### Data Preprocessing

df.drop('customerID', axis=1, inplace=True)

df[' TotalCharges'] = pd.to_numeric(df[' TotalCharges'], errors='coerce')
df[' TotalCharges'] = df[' TotalCharges'].fillna(df[' TotalCharges'].median())

le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

X = df.drop(' Churn', axis=1)
y = df[' Churn']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

### Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

### Model Training and Evaluation

# Logistic Regression
lr = LogisticRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)
print("Logistic Regression Results:\n")
print(f"Accuracy: {accuracy}")
print(f"conf matrix: {conf_matrix}")
print(f"class report: {class_report}")


# K-Nearest Neighbors
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)

accuracy_knn = accuracy_score(y_test, y_pred_knn)
conf_matrix_knn = confusion_matrix(y_test, y_pred_knn)
class_report_knn = classification_report(y_test, y_pred_knn)
print("KNN Results:\n")
print(f"KNN Accuracy: {accuracy_knn}")
print(f"Confusion Matrix:\n{conf_matrix_knn}")
print(f"Classification Report:\n{class_report_knn}")

