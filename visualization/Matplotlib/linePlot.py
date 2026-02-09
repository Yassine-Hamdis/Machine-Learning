import matplotlib.pyplot as plt
import numpy as np


# Fake data: years vs revenue
years = [2019, 2020, 2021, 2022, 2023]
revenue = [500, 700, 800, 650, 900]

plt.plot(years, revenue, marker='o', linestyle='-', color='blue')
plt.title("Company Revenue Over Time")
plt.xlabel("Year")
plt.ylabel("Revenue (K USD)")
plt.grid(True)
plt.show()
