import pandas as pd
import plotly.express as px

df = pd.read_csv("large_customers_dataset.csv")

# fig = px.box(df, x="Profession", y="Annual Income (k$)", color="Gender")
# fig.show()

fig = px.violin(df, y="Spending Score (1-100)", x="Gender", box=True, points="all")
fig.show()