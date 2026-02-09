import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ages = np.random.randint(18, 60, 200)  # 200 random ages between 18–60

plt.hist(ages, bins=20, color='purple', edgecolor='black')
plt.title("Age Distribution of Customers")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()
