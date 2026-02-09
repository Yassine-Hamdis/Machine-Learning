import matplotlib.pyplot as plt
import numpy as np


products = ['Laptop', 'Phone', 'Tablet']
sales = [120, 300, 150]

plt.bar(products, sales, color=['green', 'blue', 'orange'])
plt.title("Product Sales")
plt.xlabel("Product")
plt.ylabel("Units Sold")
plt.show()
