
# Step 1: Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Enable inline plotting (for notebooks, ignore if using VSCode)
# %matplotlib inline

# Step 2: Load the dataset
df = pd.read_csv("diabetes.csv")

# Step 3: Display the first few rows
print("\nFirst 5 rows of the dataset:")
print(df.head())

# Step 4: Check dataset info and data types
print("\nDataset Info:")
df.info()

# Step 5: Check for missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

# Step 6: Basic statistics
print("\nStatistical Summary:")
print(df.describe())

# Step 7: Check for zeroes in non-zero columns
columns_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for column in columns_with_zeros:
    print(f"Zero values in {column}: {df[column].value_counts().get(0, 0)}")

# Step 8: Replace zeros with NaN and impute (or drop later)
df[columns_with_zeros] = df[columns_with_zeros].replace(0, np.nan)

# Step 9: Impute missing values using median (can also use mean or other strategies)
df.fillna(df.median(), inplace=True)

# Step 10: Visualizations
sns.set(style="whitegrid")

# Class distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Outcome', data=df)
plt.title('Diabetes Outcome Distribution')
plt.xlabel('Outcome (0 = No, 1 = Yes)')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()

# Pairplot (optional due to size)
# sns.pairplot(df, hue='Outcome')
# plt.show()

# Step 11: Feature distribution plots
features = df.columns[:-1]
plt.figure(figsize=(15, 12))
for i, col in enumerate(features):
    plt.subplot(3, 3, i+1)
    sns.histplot(data=df, x=col, hue='Outcome', kde=True, element="step")
    plt.title(f'{col} Distribution by Outcome')
plt.tight_layout()
plt.show()

# Step 12: Boxplots to detect outliers
plt.figure(figsize=(15, 12))
for i, col in enumerate(features):
    plt.subplot(3, 3, i+1)
    sns.boxplot(x='Outcome', y=col, data=df)
    plt.title(f'{col} by Outcome')
plt.tight_layout()
plt.show()

# Step 13: Save the cleaned dataset (optional)
df.to_csv("pdiabetes_cleaned.csv", index=False)
print("\nCleaned dataset saved as 'pdiabetes_cleaned.csv'")

# Step 14: Train/Test Split and Model Training
X = df.drop('Outcome', axis=1)
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Step 15: Model Evaluation
print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\n📄 Classification Report:\n", classification_report(y_test, y_pred))

# Step 16: Feature Importance Plot
import os
os.makedirs('outputs/graphs', exist_ok=True)
importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values().plot(kind='barh')
plt.title('Feature Importances')
plt.tight_layout()
plt.savefig('outputs/graphs/feature_importance.png')
plt.close()
