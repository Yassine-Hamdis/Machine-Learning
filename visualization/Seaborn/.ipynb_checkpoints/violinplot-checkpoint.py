import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('customers_data.csv')

plt.figure(figsize=(8, 5))
sns.violinplot(data=df, x="Gender", y="SpendingScore")
plt.title("Spending Distribution by Gender")
plt.show()
