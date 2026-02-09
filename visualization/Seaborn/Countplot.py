import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('customers_data.csv')

plt.figure(figsize=(8,5))
sns.countplot(data=df, x='MembershipLevel', order=['Basic', 'Silver', 'Gold', 'Platinum'], palette='pastel')
plt.title('Membership Level Distribution')
plt.ylabel('Number of Customers')
plt.show()
