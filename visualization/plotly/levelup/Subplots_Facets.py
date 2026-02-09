import plotly.express as px
import pandas as pd

df = pd.read_csv("../large_customers_dataset.csv")

fig = px.histogram(
    df,
    x="Annual Income (k$)",
    color="Gender",
    facet_col="Country",
    title="💰 Income Distribution by Country and Gender",
    nbins=30
)
fig.show()
