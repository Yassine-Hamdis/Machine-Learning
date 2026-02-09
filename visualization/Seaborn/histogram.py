import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('customers_data.csv')

plt.figure(figsize=(10,6))
sns.histplot(data=df, x='AnnualIncome', bins=30, kde=True, color='skyblue')
#sns.histplot(df['AnnualIncome'], bins=30, kde=True, color='skyblue')
plt.title('Distribution of Annual Income')
plt.xlabel('Annual Income ($)')
plt.ylabel('Frequency')
plt.show()