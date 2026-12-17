# Walkthrough reproduction verification

The supplied Hands-On Code Walkthrough video was reviewed. This folder reproduces the displayed examples separately from the eight-observation independent assignment dataset.

## Example 1: lesson.py
Inputs and operations visible in the walkthrough:
- `x = [2, 4, 6]`
- Mean and NumPy population variance of x
- Dot product of `[2, 3]` and `[4, 5]`
- Pearson correlation of x and `x * 2`
- Initial scalar weight `w = 3.0`
- Five updates using `w -= 0.1 * 2 * w`

Recorded output: mean 4.0, variance 2.6666667, dot product 23, correlation 1.0. The weight decreases to 0.983 after five updates (rounded).

## Example 2: learn_one_weight.py
The displayed example uses:
- `x = [1.0, 2.0, 3.0]`
- `y = [2.0, 4.0, 6.0]`
- Initial weight 0.0
- Learning rate 0.05
- 12 iterations
- Residual `w*x - y`
- MSE loss `mean(residual**2)`
- Gradient `2*mean(x*residual)`

The recorded learned weight is 1.9989 (rounded).

## Learning-rate comparison
The walkthrough asks to try 0.01, 0.05 and 0.3 in separate runs, resetting the starting coefficient to zero each time. `learning_rate_comparison.py` does this with the same x/y arrays and records the loss at each iteration.

- 0.01 converges more slowly.
- 0.05 converges close to weight 2.
- 0.3 is unstable for this objective and the loss increases rapidly.

## Run
```bash
python lesson.py
python learn_one_weight.py
python learning_rate_comparison.py
```

Captured outputs are stored beside the scripts. These walkthrough examples are separate from the eight-day independent assignment task.
