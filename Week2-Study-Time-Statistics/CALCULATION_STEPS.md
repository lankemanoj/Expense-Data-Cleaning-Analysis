# Calculation Steps and Interpretation

## 1. Descriptive statistics
Study-hour observations: 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0 (N=8).

- Mean = 22.5 / 8 = **2.8125 hours**
- Median = (2.5 + 3.0) / 2 = **2.75 hours**
- Population variance (divide by N; ddof=0) = **1.55859375 hours²**
- Sample variance (divide by N-1; ddof=1) = **1.78125 hours²**
- Population standard deviation = **1.248436 hours**
- Sample standard deviation = **1.334635 hours**

## 2. Paired vector calculations
Quiz marks: 42, 48, 55, 62, 68, 74, 81, 88.

- Dot product = sum(hours[i] × marks[i]) = **1606**
- Sample covariance (ddof=1) = **21.303571**
- Pearson correlation = **0.994997**

This is a strong positive association in a small synthetic dataset; it does not prove causation.

## 3. Gradient descent
The one-feature linear model uses mean squared error (MSE). Study hours and marks are standardized, and weight and bias start at zero. After 200 iterations:
- Learning rate 0.01: final MSE = **0.01028679**
- Learning rate 0.1: final MSE = **0.00998054**

For this dataset/configuration, 0.1 reaches a slightly lower final loss. The comparison depends on the data, scaling, initialization and iteration count. The loss-versus-iteration graph is saved in outputs/gradient_descent_loss.svg and outputs/gradient_descent_loss.png.

## 4. Outlier test
Replace the final study-hour value 5.0 with 25.0:
- Mean: **2.8125 → 5.3125**
- Median: **2.75 → 2.75**
- Population variance: **1.5586 → 56.2461**

The extreme value pulls the mean upward and greatly increases variance, while the median is unchanged. Since the field is described as daily study hours, 25 hours is not physically possible within a 24-hour day. Flag it and check for a data-entry error or unit mismatch before deciding whether to exclude it; 25 could be plausible if the unit were weekly study hours.

## 5. Constant-vector test
For [5,5,5,5,5,5,5,5], mean=5, variance=0 and standard deviation=0. Pearson correlation is undefined because its denominator includes standard deviations; the script handles this explicitly instead of dividing by zero.
