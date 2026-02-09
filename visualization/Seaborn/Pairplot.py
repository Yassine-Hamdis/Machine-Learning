import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('customers_data.csv')

sns.pairplot(df[['Age', 'AnnualIncome', 'SpendingScore']], diag_kind='kde')
plt.suptitle("Pairplot of Numeric Variables", y=1.02)
plt.show()
