import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Fake dataset: experience vs salary
data = {
    'YearsExperience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Salary': [35000, 37000, 40000, 43000, 47000, 51000, 55000, 59000, 63000, 67000]
}

df = pd.DataFrame(data)

# Train the model
X = df[['YearsExperience']]
y = df['Salary']
model = LinearRegression()
model.fit(X, y)

# Make predictions
df['Predicted'] = model.predict(X)

# Plot
plt.scatter(df['YearsExperience'], df['Salary'], label="Actual")
plt.plot(df['YearsExperience'], df['Predicted'], color='red', label="Predicted Line")
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.legend()
plt.title("Linear Regression Example")
plt.grid(True)
plt.show()

# Print model params
#t tells you how much the predicted salary increases for each additional year of experience.
print("Slope (w):", model.coef_[0])
#t represents the predicted salary when YearsExperience is zero
print("Intercept (b):", model.intercept_)

# Your model predicts:
# Salary = Slope × YearsExperience + Intercept


# Evaluate the model
print("MAE:", mean_absolute_error(y, df['Predicted']))
print("RMSE:", np.sqrt(mean_squared_error(y, df['Predicted'])))
print("R² Score:", r2_score(y, df['Predicted']))