import pandas as pd
import plotly.express as px

df = pd.read_csv("large_customers_dataset.csv")


df['lat'] = 33 + (df['Age'] * 0.01)
df['lon'] = -7 + (df['Annual Income (k$)'] * 0.01)

fig = px.scatter_geo(df[:100], lat='lat', lon='lon', hover_name='Name', color="Country")
fig.show()
