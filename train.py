#!/usr/bin/env python
# coding: utf-8

# Import Dependecies

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset
from sklearn.datasets import fetch_california_housing

# Data splitting and Hyperparameter tuning
from sklearn.model_selection import train_test_split, cross_val_score, KFold

# Preprocessing
from sklearn.preprocessing import StandardScaler


# Pipeline
from sklearn.pipeline import Pipeline

# Models
from sklearn.linear_model import LinearRegression

# Evaluation metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# Configurations
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:.3f}")

# Load the dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame

#  Data Inspection and Understanding

print("Data Shape: ", df.shape)
print("\nData Information:")
print(df.info())
print("\nSummary Statistics:\n", df.describe())
print("\nfirst 5 rows:\n", df.head())

# Exploratory Data Analysis

# Check for missing values
print("\nmissing values:")
print(df.isna().sum())

# Check for duplicates
print("\nduplicates:")
print(df.duplicated().sum())

# Target Distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["MedHouseVal"], bins=30, kde=True, color="blue")
plt.title("Target Distribution")
plt.xlabel("MedHouseVal")
plt.ylabel("Frequency")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# Feature Distributions
df.drop("MedHouseVal", axis=1).hist(figsize=(15, 10), bins=20)
plt.suptitle("Feature Distributions")
plt.tight_layout()
plt.show()

# Outlier Analysis
fig, axes = plt.subplots(3, 3, figsize=(15, 10))
axes = axes.flatten()
for i, col in enumerate(df):
    sns.boxplot(data=df, x=df[col], ax=axes[i])
    axes[i].set_title(col, fontsize=10)
    axes[i].set_xlabel("")
    axes[i].set_ylabel("")
plt.suptitle("Outlier Analysis", fontweight="bold")
plt.tight_layout()
plt.show()

#  Feature Correlation
df.corr()

# Feature Correlation plot
plt.figure(figsize=(15, 8))
sns.heatmap(df.corr(), annot=True, fmt=".3f", cmap="icefire")
plt.title("Feature Correlation")
plt.show()

df.drop("MedHouseVal", axis=1).corrwith(df["MedHouseVal"]).sort_values(ascending=False)

# Strong Feature vs Target
sns.scatterplot(data = df, x = "MedInc", y = "MedHouseVal", s=10)
plt.title("Income vs House values")
plt.xlabel("Median Income($10,000)")
plt.ylabel("Median House Value($100,000)")
plt.tight_layout()
plt.show()

# Location plot
colors = sns.color_palette("viridis", len(df))
sns.scatterplot(data = df, x = "Longitude", y = "Latitude", hue="MedHouseVal", palette="magma")
plt.title("Latitude vs Longitude")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()
plt.show()

# Data Cleaning / Preprocessing
df["MedHouseVal"].value_counts().sort_values(ascending=False).head()
df = df[df["MedHouseVal"] < 5.0].reset_index(drop=True)
print(f"\nRemaining rows after dropping the capped target: {len(df)}" )


# Target Distribution after dropping the capped
plt.figure(figsize=(10, 5))
sns.histplot(data = df, x= df["MedHouseVal"], bins=30, kde=True, color="blue")
plt.title("Target Distribution(cap removed)")
plt.xlabel("MedHouseVal")
plt.ylabel("Frequency")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

df["MedHouseVal"].value_counts().sort_values(ascending=False).head()

# Model Development and Training
# Creating Features and Target variables
X = df.drop("MedHouseVal", axis = 1)
y= df["MedHouseVal"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# Model

model_pipeline = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])

# Training
model_pipeline.fit(X_train, y_train)

# Prediction
y_pred = model_pipeline.predict(X_test)
print("\nPredicted values:")
print(y_pred)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n========= EVALUATION METRICS =========")
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2: {r2:.2f}")

# Cross Validation
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model_pipeline, X_train, y_train, cv=kfold, scoring='neg_root_mean_squared_error')
cv_scores = -cv_scores

print("Fold scores:", cv_scores.round(4))
print(f"Mean RMSE: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# Actual vs Predicted values
comparison = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred})

print("\nActual vs Predicted values:")
print(comparison.head(20))

# Actual vs Predicted plot
plt.figure(figsize=(8, 6))
plt.scatter(y_test.values, y_pred)

# Perfect prediction line
min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())
plt.plot([min_value, max_value], [min_value, max_value])

plt.title("Actual vs Predicted values")
plt.xlabel("Actual values")
plt.ylabel("Predicted values")
plt.tight_layout()
plt.show()

# Residual Analysis
residuals = (y_test - y_pred)

plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals)
plt.axhline(y=0)
plt.title("Residual plot")
plt.xlabel("Predicted values")
plt.ylabel("Residuals")

plt.tight_layout()
plt.show()

# Model Interpretation (Feature Importance)
importances = (model_pipeline.named_steps['model'].coef_)
feature_importance = pd.DataFrame({'Features': X.columns, 'Importance': importances}).sort_values(by ='Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# Prediction on New Data
# Select one row from the test set as an example
new_data = X_test.iloc[
    [0]
]

prediction = model_pipeline.predict(
    new_data
)

print("\n========== NEW DATA PREDICTION ==========")

print("Test features:")

print(new_data)

print(f"House Price Prediction: ${prediction[0] * 100_000:,.2f}")

# Save the model
import joblib

joblib.dump(
    model_pipeline,
    "house_price_reg_model.pkl"
)
print(
    "\nFinal model saved as: house_price_reg_model.pkl"
)



