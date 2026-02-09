import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('customers_data.csv')

g = sns.FacetGrid(df, col="Gender", row="Country")
g.map_dataframe(sns.histplot, x="SpendingScore", bins=20)
plt.show()
