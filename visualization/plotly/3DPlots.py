import pandas as pd
import plotly.express as px
df = pd.read_csv("large_customers_dataset.csv") 

fig = px.scatter_3d(df, x="Age", y="Annual Income (k$)", z="Spending Score (1-100)", color="Gender")
fig.show()