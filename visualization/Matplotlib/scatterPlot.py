import numpy as np
import matplotlib.pyplot as plt

income = np.random.randint(2000, 8000, 100)
spending= np.random.randint(100, 1000, 100)

plt.scatter(income, spending, color='red', alpha=0.6)
plt.title("Income vs Spending")
plt.xlabel("Income (USD)")
plt.ylabel("Spending (USD)")
plt.show()