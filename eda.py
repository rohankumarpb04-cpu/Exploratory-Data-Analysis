# ==========================================
# TITANIC DATA - EXPLORATORY DATA ANALYSIS
# ==========================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("Titanic-Dataset.csv")

print("Dataset Loaded Successfully!\n")

# ------------------------------------------
# 1. BASIC INFORMATION
# ------------------------------------------

print("First 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

# ------------------------------------------
# 2. SUMMARY STATISTICS
# ------------------------------------------

print("\nSummary Statistics")
print(df.describe())

print("\nMean")
print(df.mean(numeric_only=True))

print("\nMedian")
print(df.median(numeric_only=True))

print("\nStandard Deviation")
print(df.std(numeric_only=True))

# ------------------------------------------
# 3. HISTOGRAMS
# ------------------------------------------

numeric_columns = df.select_dtypes(include=["int64","float64"]).columns

for column in numeric_columns:

    plt.figure(figsize=(6,4))

    plt.hist(df[column].dropna(), bins=20)

    plt.title("Histogram of " + column)

    plt.xlabel(column)

    plt.ylabel("Frequency")

    plt.show()

# ------------------------------------------
# 4. BOXPLOTS
# ------------------------------------------

for column in numeric_columns:

    plt.figure(figsize=(6,4))

    sns.boxplot(y=df[column])

    plt.title("Boxplot of " + column)

    plt.show()

# ------------------------------------------
# 5. PAIRPLOT
# ------------------------------------------

sns.pairplot(df[numeric_columns])

plt.show()

# ------------------------------------------
# 6. CORRELATION MATRIX
# ------------------------------------------

plt.figure(figsize=(10,8))

correlation = df[numeric_columns].corr()

sns.heatmap(correlation,
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Matrix")

plt.show()

# ------------------------------------------
# 7. BASIC OBSERVATIONS
# ------------------------------------------

print("\n========== OBSERVATIONS ==========\n")

print("1. Check the histograms to understand the distribution of data.")

print("2. Check the boxplots to identify outliers.")

print("3. The heatmap shows relationships between numeric features.")

print("4. Dark red means strong positive correlation.")

print("5. Dark blue means strong negative correlation.")

print("6. Values close to 0 indicate weak correlation.")

print("\nEDA Completed Successfully!")