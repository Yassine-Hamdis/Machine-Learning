import dash
from dash import dcc, html, Input, Output
import pandas as pd
import plotly.express as px

# Load your dataset
df = pd.read_csv("../large_customers_dataset.csv")

# Initialize app
app = dash.Dash(__name__)
server = app.server  # for deployment if needed

# Layout
app.layout = html.Div([
    html.H1("📊 Customer Insights Dashboard"),
    
    html.Div([
        html.Label("Select Country:"),
        dcc.Dropdown(
            options=[{"label": c, "value": c} for c in df["Country"].unique()],
            value=df["Country"].unique()[0],
            id="country-filter"
        ),
        html.Label("Select Gender:"),
        dcc.RadioItems(
            options=[{"label": g, "value": g} for g in df["Gender"].unique()],
            value="Male",
            id="gender-filter"
        )
    ], style={"width": "40%", "margin": "auto"}),

    dcc.Graph(id="income-hist"),
    dcc.Graph(id="spending-bar")
])

# Callbacks
@app.callback(
    [Output("income-hist", "figure"),
     Output("spending-bar", "figure")],
    [Input("country-filter", "value"),
     Input("gender-filter", "value")]
)
def update_charts(selected_country, selected_gender):
    filtered_df = df[(df["Country"] == selected_country) & (df["Gender"] == selected_gender)]

    hist_fig = px.histogram(
        filtered_df, x="Annual Income (k$)", nbins=20,
        title="Income Distribution"
    )

    bar_fig = px.bar(
        filtered_df.groupby("Profession")["Spending Score (1-100)"].mean().reset_index(),
        x="Profession", y="Spending Score (1-100)",
        title="Average Spending Score by Profession"
    )

    return hist_fig, bar_fig

# Run
if __name__ == "__main__":
    app.run(debug=True)
