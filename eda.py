# =========================================
# 1. IMPORT LIBRARIES
# =========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Optional settings
sns.set_style("whitegrid")


# =========================================
# 2. LOAD DATASET
# =========================================
df = pd.read_excel("Dataset.xlsx")

# =========================================
# 3. BASIC DATA EXPLORATION
# =========================================
print("\n First 5 Rows:\n", df.head())

print("\n Last 5 Rows:\n", df.tail())

print("\n Shape of Dataset:", df.shape)

print("\n Columns:\n", df.columns)

print("\n Data Info:\n")
print(df.info())

print("\n Missing Values:\n", df.isnull().sum())

print("\n Statistical Summary:\n", df.describe())


# =========================================
# 4. DATA CLEANING
# =========================================
# Remove duplicates
df = df.drop_duplicates()

# Fill missing values (if any)
df.fillna(method='ffill', inplace=True)

print("\n After Cleaning - Missing Values:\n", df.isnull().sum())


# =========================================
# 5. UNIVARIATE ANALYSIS
# =========================================

# Gender Distribution
plt.figure()
sns.countplot(x='Gender', data=df)
plt.title("Gender Distribution")
plt.show()

# Stress Level Distribution
plt.figure()
sns.countplot(x='Stress_Level', data=df)
plt.title("Stress Level Distribution")
plt.show()

# Mental Health Score Distribution
plt.figure()
sns.histplot(df['Mental_Health_Score'], kde=True)
plt.title("Mental Health Score Distribution")
plt.show()


# =========================================
# 6. BIVARIATE ANALYSIS
# =========================================

# Social Media Usage vs Mental Health
plt.figure()
sns.scatterplot(x='Avg_Daily_Usage_Hours', y='Mental_Health_Score', data=df)
plt.title("Social Media Usage vs Mental Health")
plt.show()

# Sleep vs Stress Level
plt.figure()
sns.boxplot(x='Stress_Level', y='Sleep_Hours_Per_Night', data=df)
plt.title("Sleep Hours vs Stress Level")
plt.show()

# Study Hours vs Mental Health
plt.figure()
sns.scatterplot(x='Study_Hours', y='Mental_Health_Score', data=df)
plt.title("Study Hours vs Mental Health")
plt.show()


# =========================================
# 7. CORRELATION HEATMAP
# =========================================
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Heatmap")
plt.show()


# =========================================
# 8. GROUP ANALYSIS
# =========================================

# Average Mental Health by Gender
print("\n Average Mental Health Score by Gender:\n")
print(df.groupby('Gender')['Mental_Health_Score'].mean())

# Average Usage by Stress Level
print("\n Avg Social Media Usage by Stress Level:\n")
print(df.groupby('Stress_Level')['Avg_Daily_Usage_Hours'].mean())


# =========================================
# 9. MULTIVARIATE ANALYSIS
# =========================================

# Pairplot
sns.pairplot(df)
plt.show()


# =========================================
# 10. KEY INSIGHTS (PRINT STATEMENTS)
# =========================================

print("\n ----------- INSIGHTS -----------")

print("1. Check if higher social media usage impacts mental health negatively.")
print("2. Observe if less sleep leads to higher stress levels.")
print("3. Study relationship between study hours and mental health.")
print("4. Compare gender-based differences in stress and mental health.")

print("\n EDA Completed Successfully!")