"""Reproduction of the simple linear-gradient-descent walkthrough example."""
import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 4.0, 6.0])
weight = 0.0
learning_rate = 0.05

print("Walkthrough reproduction")
print("x:", x.tolist())
print("y:", y.tolist())
print("Initial weight:", weight)
print("Learning rate:", learning_rate)

for iteration in range(1, 4):
    residual = weight * x - y
    gradient = 2 * np.mean(x * residual)
    loss = np.mean(residual ** 2)
    weight -= learning_rate * gradient
    print(f"Iteration {iteration}: loss={loss:.6f}, gradient={gradient:.6f}, updated_weight={weight:.6f}")

print("Final weight:", round(float(weight), 6))
