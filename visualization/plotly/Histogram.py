import plotly.express as px
import pandas as pd

df = pd.read_csv("large_customers_dataset.csv")

fig = px.histogram(df, x="Age", nbins=300, color="Gender")
fig.show()
