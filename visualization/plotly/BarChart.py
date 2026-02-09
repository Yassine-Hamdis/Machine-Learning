import plotly.express as px
import pandas as pd

df = pd.read_csv("large_customers_dataset.csv")

fig = px.bar(df, x="Country", y="Annual Income (k$)", color="Gender", barmode="group")
fig.show()
