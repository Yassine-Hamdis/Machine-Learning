import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('customers_data.csv')

sns.catplot(data=df, x="Country", y="SpendingScore", kind="box", hue="Gender")
plt.title("Spending by Region & Gender")
plt.show()
