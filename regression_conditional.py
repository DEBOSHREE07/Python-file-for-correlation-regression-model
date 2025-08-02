import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

# Step 1: Simulate some data
np.random.seed(42)
X = np.linspace(0, 10, 100)
# True relationship with some noise
Y = 2 * X + 3 + np.random.normal(0, 3, size=X.shape)

# Step 2: Fit a regression model
model = LinearRegression()
model.fit(X.reshape(-1, 1), Y)

# Step 3: Predict mean values (conditional expectations)
Y_pred = model.predict(X.reshape(-1, 1))

# Step 4: Visualize actual vs predicted and conditional distributions
plt.figure(figsize=(12, 6))

# Scatter plot: actual data
sns.scatterplot(x=X, y=Y, label='Actual Y')

# Line: regression line (conditional expectation)
plt.plot(X, Y_pred, color='red', label='Regression Line (E[Y | X])', linewidth=2)

# Add vertical slices showing conditional distributions at selected X values
for x_val in [2, 5, 8]:
    idx = np.abs(X - x_val) < 0.5
    y_slice = Y[idx]
    sns.kdeplot(x=y_slice, bw_adjust=0.5, label=f'P(Y | X={x_val:.0f})')

plt.xlabel('X')
plt.ylabel('Y')
plt.title('Regression vs Conditional Distribution')
plt.legend()
plt.tight_layout()
plt.show()