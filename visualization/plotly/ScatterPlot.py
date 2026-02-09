import plotly.express as px
import pandas as pd


df = pd.read_csv("large_customers_dataset.csv")
print(df.head())

fig = px.scatter(df, x="Age", y="Spending Score (1-100)", color="Gender", size="Annual Income (k$)", hover_name="Name")
fig.show()
