import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

df = pd.read_csv("ecommerce_sales.csv")

df.columns = df.columns.str.strip()

df['Total_Sales'] = df['Quantity'] * df['UnitPrice']

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

df['Month'] = df['InvoiceDate'].dt.month
df['Year'] = df['InvoiceDate'].dt.year

df.dropna(inplace=True)

print("First 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

total_sales = df['Total_Sales'].sum()
print("\nTotal Sales Overall:", round(total_sales, 2))

top_products = df.groupby('Description')['Total_Sales'].sum().sort_values(ascending=False)
print("\nTop 5 Products by Sales:")
print(top_products.head())

country_sales = df.groupby('Country')['Total_Sales'].sum()
print("\nSales by Country:")
print(country_sales)

plt.figure(figsize=(8, 5))
sns.histplot(df['Total_Sales'], kde=True, color='skyblue')
plt.title("Distribution of Sales")
plt.xlabel("Sales Value")
plt.ylabel("Frequency")
plt.savefig('sales_distribution.png')

plt.figure(figsize=(10, 6))
top_products.head(10).plot(kind='bar', color='teal')
plt.title("Top 10 Products by Total Sales")
plt.xlabel("Product Description")
plt.ylabel("Total Sales")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('top_products.png')

plt.figure(figsize=(8, 8))
country_sales.plot(kind='pie', autopct='%1.1f%%', startangle=140, cmap='Pastel1')
plt.title("Sales Share by Country")
plt.ylabel("")
plt.savefig('sales_by_country.png')

monthly_sales = df.groupby('Month')['Total_Sales'].sum()
plt.figure(figsize=(10, 5))
monthly_sales.sort_index().plot(marker='o', linestyle='-', color='b')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.savefig('monthly_sales_trend.png')

plt.figure(figsize=(10, 5))
sns.barplot(x='Country', y='Total_Sales', data=df, estimator=sum, errorbar=None, palette='viridis')
plt.title("Total Sales by Country")
plt.savefig('country_sales_bar.png')

plt.figure(figsize=(10, 6))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig('correlation_heatmap.png')