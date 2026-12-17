import numpy as np

x = np.array([1., 2., 3.])
y = np.array([2., 4., 6.])
rates = (0.01, 0.05, 0.3)
iterations = 12

for rate in rates:
    w = 0.0
    loss_history = []
    print(f"\nLearning rate: {rate}")
    for step in range(iterations):
        residual = w * x - y
        loss = float(np.mean(residual ** 2))
        gradient = float(2 * np.mean(x * residual))
        loss_history.append(loss)
        print(f"step={step:02d}, weight={w:.4f}, loss={loss:.4f}")
        w -= rate * gradient
    final_loss = float(np.mean((w * x - y) ** 2))
    print(f"Final weight={w:.4f}, final loss={final_loss:.6f}")
