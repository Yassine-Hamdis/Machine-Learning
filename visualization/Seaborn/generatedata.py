
import pandas as pd
import numpy as np
import random

# Set seed for reproducibility
np.random.seed(42)

# Fake data generation
num_rows = 1000
customer_ids = np.arange(1001, 1001 + num_rows)
ages = np.random.randint(18, 70, size=num_rows)
genders = np.random.choice(['Male', 'Female'], size=num_rows)
countries = np.random.choice(['France', 'Germany', 'USA', 'Spain', 'Canada', 'Morocco'], size=num_rows)
annual_incomes = np.random.normal(50000, 15000, size=num_rows).astype(int)
spending_scores = np.clip(np.random.normal(50, 25, size=num_rows).astype(int), 1, 100)
membership_levels = np.random.choice(['Basic', 'Silver', 'Gold', 'Platinum'], size=num_rows, p=[0.3, 0.3, 0.25, 0.15])

# Assemble DataFrame
df = pd.DataFrame({
    'CustomerID': customer_ids,
    'Age': ages,
    'Gender': genders,
    'Country': countries,
    'AnnualIncome': annual_incomes,
    'SpendingScore': spending_scores,
    'MembershipLevel': membership_levels
})

# Save to CSV
df.to_csv('customers_data.csv', index=False)

print("✅ 1000-row dataset saved as 'customers_data.csv'")