import pandas as pd

# Step 1: Load dirty CSV
df = pd.read_csv("dirty_cafe_sales.csv",  na_values=['ERROR', 'UNKNOWN', ' ', '', 'NULL'])

# Step 2: Check for nulls
print("Missing:\n", df.isnull().sum())


print(df.head())

# Step 3: Fill missing revenue with mean
df['Total_Spent'].fillna(df['Total_Spent'].mean(), inplace=True)

# Step 4: Remove invalid rows (like negative sales)
df = df[df['Price_Per_Unit'] >= 0]

#export to csv
df.to_csv("few_dirty_sales.csv")

# add a new column
df['name_length'] = df['Item'].str.len()
print(df.head())


print("lines incompleted:\n", df[df['Location'].isnull()])

