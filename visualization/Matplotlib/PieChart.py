import matplotlib.pyplot as plt
import numpy as np

labels = ['Python', 'Java', 'C++', 'Ruby']
sizes = [215, 130, 245, 210]

plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140)
plt.axis('equal')  # Equal aspect ratio = circle
plt.title("Pie Chart")
plt.show()
