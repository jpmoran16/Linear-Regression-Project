"""
Gradient descent for linear regression.
Finds optimal weights/coefficients to predict house price from features.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge


def mse(y_true, y_pred):
    """Mean squared error: (1/n) * sum((y_true - y_pred)²)."""
    return np.mean((y_true - y_pred) ** 2)


def r2_score(y_true, y_pred):
    """R² (coefficient of determination): 1 - SS_res / SS_tot."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0


def standardize(X):
    """Standardize features: zero mean, unit variance."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std == 0, 1, std)  # avoid division by zero
    return (X - mean) / std, mean, std


def gradient_descent(X, y, learning_rate=0.01, epochs=1000, tol=1e-6, track_loss=False,
                     l2_penalty=0.0):
    """
    Batch gradient descent for linear regression.
    Minimizes: MSE + l2_penalty * ||w[1:]||^2  (L2 on weights only, not intercept)
    """
    n, d = X.shape
    w = np.zeros(d)
    loss_history = [] if track_loss else None

    for epoch in range(epochs):
        y_pred = X @ w
        error = y_pred - y
        gradient = (2 / n) * X.T @ error

        # L2 regularization: add 2 * alpha * w for non-intercept weights
        if l2_penalty > 0:
            gradient = gradient.copy()
            gradient[1:] += 2 * l2_penalty * w[1:]

        w_new = w - learning_rate * gradient

        if track_loss:
            mse_val = np.mean(error ** 2)
            ridge_val = l2_penalty * np.sum(w[1:] ** 2) if l2_penalty > 0 else 0
            loss_history.append(mse_val + ridge_val)

        # Check convergence
        if np.linalg.norm(w_new - w) < tol:
            print(f"Converged at epoch {epoch + 1}")
            break
        w = w_new

    return w, loss_history


# --- L2 Regularization (Ridge) Toggle ---
USE_RIDGE = False   # Set to True to enable Ridge regression
RIDGE_ALPHA = 1.0   # L2 penalty strength (sklearn convention; used when USE_RIDGE=True)


def main():
    # Load data
    data_path = Path(__file__).parent / "house_data.csv"
    df = pd.read_csv(data_path)

    X = df[["square_footage", "bedrooms", "age"]].values
    y = df["price"].values.reshape(-1)

    # Standardize features (important for gradient descent)
    X_scaled, X_mean, X_std = standardize(X)

    # Add intercept column (ones)
    X_b = np.c_[np.ones(len(X_scaled)), X_scaled]

    # Run gradient descent
    # Scale penalty: we minimize MSE + l2*||w||^2; sklearn minimizes ||Xw-y||^2 + alpha*||w||^2
    # So l2 = alpha/n to match sklearn's Ridge
    n_samples = len(y)
    l2 = (RIDGE_ALPHA / n_samples) if USE_RIDGE else 0.0
    model_name = "Ridge (L2)" if USE_RIDGE else "OLS"
    weights, loss_history = gradient_descent(
        X_b, y, learning_rate=0.1, epochs=5000, track_loss=True, l2_penalty=l2
    )
    if USE_RIDGE:
        print(f"\n[L2 Regularization ON] alpha = {RIDGE_ALPHA}")

    # Interpret coefficients
    # Weights[0] is intercept (in scaled space); we need to map back
    intercept = weights[0] - np.sum(weights[1:] * (X_mean / X_std))
    coef_sqft = weights[1] / X_std[0]
    coef_bedrooms = weights[2] / X_std[1]
    coef_age = weights[3] / X_std[2]

    print("\n--- Optimal weights (original scale) ---")
    print(f"Intercept:     {intercept:,.2f}")
    print(f"square_footage: {coef_sqft:,.2f} (price per sqft)")
    print(f"bedrooms:      {coef_bedrooms:,.2f}")
    print(f"age:           {coef_age:,.2f} (price per year)")

    # Evaluation metrics
    y_pred = X_b @ weights
    print(f"\nTraining MSE:  {mse(y, y_pred):,.2f}")
    print(f"Training RMSE: ${np.sqrt(mse(y, y_pred)):,.2f}")
    print(f"R² score:      {r2_score(y, y_pred):.4f}")

    # Compare with scikit-learn (closed-form solution)
    if USE_RIDGE:
        # Use standardized X; sklearn doesn't penalize intercept
        sk_model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
        sk_model.fit(X_scaled, y)
        y_pred_sk = sk_model.predict(X_scaled)
        sk_intercept_orig = sk_model.intercept_ - np.sum(sk_model.coef_ * (X_mean / X_std))
        sk_coefs_raw = (
            sk_intercept_orig,
            sk_model.coef_[0] / X_std[0],
            sk_model.coef_[1] / X_std[1],
            sk_model.coef_[2] / X_std[2],
        )
    else:
        sk_model = LinearRegression()
        sk_model.fit(X, y)
        y_pred_sk = sk_model.predict(X)
        sk_coefs_raw = [sk_model.intercept_, *sk_model.coef_]

    print("\n" + "=" * 55)
    print(f"Comparison with scikit-learn {model_name}")
    print("=" * 55)
    print("\nCoefficients (original scale):")
    print(f"{'':15} {'Gradient Descent':>18} {'sklearn':>18} {'Diff':>12}")
    print("-" * 55)
    gd_coefs = [intercept, coef_sqft, coef_bedrooms, coef_age]
    sk_coefs = sk_coefs_raw if USE_RIDGE else [sk_model.intercept_, *sk_model.coef_]
    names = ["Intercept", "square_footage", "bedrooms", "age"]
    for name, gd, sk in zip(names, gd_coefs, sk_coefs):
        diff = abs(gd - sk)
        print(f"{name:15} {gd:>18,.2f} {sk:>18,.2f} {diff:>12,.4f}")
    print("-" * 55)
    print(f"{'MSE':15} {mse(y, y_pred):>18,.2f} {mse(y, y_pred_sk):>18,.2f}")
    print(f"{'R²':15} {r2_score(y, y_pred):>18.4f} {r2_score(y, y_pred_sk):>18.4f}")
    print("\n[OK] Results match within numerical precision." if np.allclose(gd_coefs, sk_coefs, rtol=1e-3) else "\n[!] Small differences may be due to convergence tolerance.")

    # Plot training loss over iterations
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(loss_history, color="#2e86ab", linewidth=2)
    ax.set_xlabel("Iteration (epoch)")
    ax.set_ylabel("MSE (Training Loss)")
    ax.set_title(f"Gradient Descent ({model_name}): Training Loss vs. Iterations")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plot_path = Path(__file__).parent / "training_loss.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to: {plot_path}")

    # Plot predictions vs. actual values
    fig2, ax2 = plt.subplots(figsize=(8, 8))
    ax2.scatter(y, y_pred, alpha=0.6, color="#2e86ab", edgecolors="white", linewidth=0.5)
    min_val = min(y.min(), y_pred.min())
    max_val = max(y.max(), y_pred.max())
    ax2.plot([min_val, max_val], [min_val, max_val], "k--", lw=2, label="Perfect prediction (y=x)")
    ax2.set_xlabel("Actual Price ($)")
    ax2.set_ylabel("Predicted Price ($)")
    ax2.set_title(f"Predictions vs. Actual - {model_name} (R² = {r2_score(y, y_pred):.4f})")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect("equal", adjustable="box")
    fig2.tight_layout()
    pred_plot_path = Path(__file__).parent / "predictions_vs_actual.png"
    fig2.savefig(pred_plot_path, dpi=150)
    plt.close(fig2)
    print(f"Plot saved to: {pred_plot_path}")


if __name__ == "__main__":
    main()
