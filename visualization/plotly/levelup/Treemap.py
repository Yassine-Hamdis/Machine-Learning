import plotly.express as px
import pandas as pd

df = pd.read_csv("../large_customers_dataset.csv")

# fig = px.treemap(
#     df,
#     path=["Country", "Profession"],
#     values="Annual Income (k$)",
#     color="Spending Score (1-100)",
#     color_continuous_scale="RdBu",
#     title="Annual Income by Country and Profession"
# )
# fig.show()


fig = px.sunburst(
    df,
    path=["Country", "Profession"],
    values="Annual Income (k$)",
    color="Spending Score (1-100)",
    color_continuous_scale="Agsunset",
    title="Sunburst of Income Distribution"
)
fig.show()
