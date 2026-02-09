import plotly.express as px
import pandas as pd

df = pd.read_csv("../large_customers_dataset.csv")

# Simulate number of customers per country
country_counts = df["Country"].value_counts().reset_index()
country_counts.columns = ["Country", "Customers"]

fig = px.choropleth(
    country_counts,
    locations="Country",
    locationmode="country names",
    color="Customers",
    color_continuous_scale="Viridis",
    title="🌍 Customers Distribution by Country"
)
fig.show()
