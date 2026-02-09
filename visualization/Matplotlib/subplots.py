import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0, 10, 100)

plt.figure(figsize=(10,5))

# First plot
plt.subplot(1, 3, 1)
plt.plot(x, np.sin(x))
plt.title("sin(x)", color='blue')

# Second plot
plt.subplot(1, 3, 2)
plt.plot(x, np.cos(x), color='orange')
plt.title("cos(x)")

# third plot
plt.subplot(1, 3, 3)
plt.plot(x, x**2)
plt.title("cos(x)", color='green')

plt.tight_layout()
plt.show()
