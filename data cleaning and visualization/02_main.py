import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "01_iris.csv")

# Display first 5 rows
print(df.head())

# Dataset Information
print(df.info())

# Check Missing Values
print(df.isnull().sum())

# Check Duplicates
print("Duplicate Rows:", df.duplicated().sum())

# Remove Duplicates
df = df.drop_duplicates()

# Statistical Summary
print(df.describe())

# Visualize: Species Count
sns.countplot(x="species", data=df)
plt.title("Count of Each Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.show()

# Visualize: Pairplot
sns.pairplot(df, hue="species")
plt.show()

# Visualize: Correlation Heatmap    
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

# Box plot (outlier detection)
plt.figure(figsize=(10, 6))
sns.boxplot(x="species", y="sepal_length", data=df)
plt.title("Box Plot of Sepal Length by Species")
plt.xlabel("Species")
plt.ylabel("Sepal Length")
plt.show()

# Scatter plot (Sepal Length vs Sepal Width)
plt.figure(figsize=(10, 6)) 
sns.scatterplot(x="sepal_length", y="sepal_width", hue="species", data=df)
plt.title("Sepal Length vs Sepal Width")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.show()


