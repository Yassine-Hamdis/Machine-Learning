import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('customers_data.csv')

plt.figure(figsize=(8, 5))
sns.swarmplot(data=df, x="Country", y="SpendingScore", hue="Gender")
plt.title("Spend by Region + Gender")
plt.show()