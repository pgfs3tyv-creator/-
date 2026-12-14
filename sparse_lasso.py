"""
Sparse modeling (Lasso regression) example.
Only a small subset of features carries signal in the generated data.
"""

import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    # 200 samples and 30 features, of which only 10 are informative.
    X, y, true_coef = make_regression(
        n_samples=200,
        n_features=30,
        n_informative=10,
        noise=15.0,
        coef=True,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
    )

    # Standardize features before applying Lasso.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lasso", Lasso(max_iter=10000)),
    ])

    # Select the L1 regularization strength (alpha) with cross-validation.
    param_grid = {
        "lasso__alpha": np.logspace(-3, 1, 50),
    }

    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    lasso = best_model.named_steps["lasso"]

    print(f"Selected alpha: {search.best_params_['lasso__alpha']:.6f}")
    print(f"Training R^2: {best_model.score(X_train, y_train):.4f}")
    print(f"Test R^2: {best_model.score(X_test, y_test):.4f}")
    print(f"Non-zero coefficients: {np.count_nonzero(lasso.coef_)}")
    print(f"Zero coefficients: {np.count_nonzero(lasso.coef_ == 0)}")

    print("\nCoefficients sorted by absolute value:")
    for index in np.argsort(np.abs(lasso.coef_))[::-1]:
        status = "selected" if lasso.coef_[index] != 0 else "zero"
        print(f"x{index:02d}: {lasso.coef_[index]:10.4f} ({status})")


if __name__ == "__main__":
    main()
