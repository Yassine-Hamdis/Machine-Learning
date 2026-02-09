import plotly.express as px
import pandas as pd

df = pd.read_csv("large_customers_dataset.csv")

# Let's fake some time-series data
df_sorted = df.sort_values("Age")
fig = px.line(df_sorted[:100], x="Age", y="Annual Income (k$)", color="Gender")
fig.show()
