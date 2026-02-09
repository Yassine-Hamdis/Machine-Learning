import pandas as pd

df = pd.read_excel("Cola.xlsx")

# print(df.head())

# print(df.info())
# print(df.describe())
# print(df.columns)
print(df.isnull().sum())
# print(df.__dataframe__)
print(df[df['Unnamed: 1'].isnull()])
