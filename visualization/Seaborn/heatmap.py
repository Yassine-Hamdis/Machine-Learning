import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("customers_data.csv")  # or whatever name we gave

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()
