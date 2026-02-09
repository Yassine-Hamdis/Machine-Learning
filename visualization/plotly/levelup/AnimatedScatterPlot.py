import numpy as np
import plotly.express as px
import pandas as pd

df = pd.read_csv("../large_customers_dataset.csv")


df["Year"] = np.random.choice([2022, 2023, 2024], size=len(df))

fig = px.scatter(
    df,
    x="Age",
    y="Annual Income (k$)",
    animation_frame="Year",
    color="Gender",
    size="Spending Score (1-100)",
    hover_name="Profession",
    title="👥 Income vs Age Over Time",
    size_max=45
)
fig.show()
