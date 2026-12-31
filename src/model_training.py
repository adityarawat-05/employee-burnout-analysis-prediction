"""Model definitions and cross-validation helpers."""

from typing import Dict

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42


def get_regression_models() -> Dict[str, object]:
    """Create the required baseline and regression models."""
    return {
        "Dummy Regressor": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def tune_gradient_boosting(
    X,
    y,
    preprocessor,
):
    """Tune Gradient Boosting with training data only."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
        ]
    )
    parameter_distributions = {
        "model__n_estimators": [100, 150, 200, 250],
        "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "model__max_depth": [2, 3, 4],
        "model__subsample": [0.8, 0.9, 1.0],
        "model__min_samples_leaf": [1, 3, 5],
    }
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=parameter_distributions,
        n_iter=12,
        cv=3,
        scoring="neg_root_mean_squared_error",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X, y)
    return search
