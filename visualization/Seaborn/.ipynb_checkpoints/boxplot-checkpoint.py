import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('customers_data.csv')

plt.figure(figsize=(8,5))
sns.boxplot(data=df, x='Gender', y='SpendingScore', palette='Set2')
plt.title('Spending Score by Gender')
plt.show()


plt.figure(figsize=(10,5))
sns.boxplot(data=df, x='Country', y='SpendingScore', palette='viridis')
plt.xticks(rotation=45)
plt.title('Spending Score by Country')
plt.show()
