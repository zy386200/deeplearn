import numpy as np

rng = np.random.default_rng(42)
num_samples = 100
X = rng.standard_normal((num_samples, 2))

true_w = np.array([[2.0],[-3.0]])
true_b = 1.0
y = X @ true_w + true_b

w = np.array([[0.0],[0.0]])
b = 0.0
learning_rate = 0.01
num_steps = 1000

for step in range(num_steps):

    y_pred = X @ w + b
    error = y_pred - y
    loss = np.mean(error**2)

    print(f"step {step}, loss {loss}")
    print(f"w {w}, b {b}")

    grad_w = (2.0 / num_samples) * (X.T @ error)
    grad_b = 2.0 * np.mean(error)

    w -= learning_rate * grad_w
    b -= learning_rate * grad_b



y_pred = X @ w + b
error = y_pred - y
loss = np.mean(error**2)

print(f"final_loss {loss}")