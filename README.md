# Performance-Comparison-of-Polynomial-Regression-Models-on-Noisy-Sinusoidal-Data
Comparison of Polynomial Linear Regression, Lasso, and Ridge models on noisy sinusoidal data using Scikit-Learn.

# Polynomial Regression Comparison on Noisy Sinusoidal Data

## Project Overview

This project investigates the performance of polynomial regression models on a noisy sinusoidal dataset. Three regression algorithms are compared:

- Linear Regression
- Lasso Regression
- Ridge Regression

The objective is to evaluate how the polynomial degree affects each model's prediction accuracy and determine the optimal polynomial degree using Mean Squared Error (MSE).

---

## Dataset

A synthetic dataset is generated using the sine function.

- Input range: **0° to 360°**
- Step size: **0.5°**
- Target function:

\[
y = \sin(x) + \epsilon
\]

where:

- \(x\) is measured in degrees.
- \(\epsilon\) is Gaussian noise with:

```python
mean = 0
std = 1
noise_factor = 0.2
```

The final dataset is generated as:

```python
y = sin(x) + noise * 0.2
```

---

## Data Splitting

The dataset is divided into training and testing sets using:

- Training set: 80%
- Testing set: 20%
- `shuffle=False`

This means the model is trained on the first part of the sine wave and evaluated on the remaining unseen region.

---

## Machine Learning Pipeline

Each experiment is implemented using Scikit-Learn's Pipeline.

Pipeline structure:

```
StandardScaler
        ↓
PolynomialFeatures
        ↓
Regression Model
```

Polynomial degrees from **1 to 24** are evaluated.

---

## Models

### 1. Linear Regression

Polynomial regression using ordinary least squares.

---

### 2. Lasso Regression

L1 regularization is applied to reduce model complexity.

Parameters:

```python
alpha = 0.01
max_iter = 10000
```

---

### 3. Ridge Regression

L2 regularization is applied to improve generalization.

Parameters:

```python
alpha = 0.01
```

---

## Evaluation Metric

The performance of each model is evaluated using **Mean Squared Error (MSE)**.

```python
from sklearn.metrics import mean_squared_error
```

The best polynomial degree is selected as:

```python
best_degree = min(mse_result, key=mse_result.get)
```

---

## Visualizations

The project generates several visualizations, including:

- Noisy sinusoidal dataset
- Polynomial regression curves
- MSE vs Polynomial Degree
- Best polynomial fit for each model
- Comparison between training data, testing data, and predictions

---

## Technologies

- Python
- NumPy
- Matplotlib
- Scikit-Learn

---

## Learning Objectives

This project demonstrates:

- Polynomial feature engineering
- Machine learning pipelines
- Linear Regression
- Lasso Regression (L1 Regularization)
- Ridge Regression (L2 Regularization)
- Model evaluation using MSE
- Effect of polynomial degree on model complexity
- Comparison of regularized and non-regularized regression models


---


Machine Learning Practice Project
