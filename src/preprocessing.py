#this is the python script for the preprocessing pipeling
# AI-assisted code: Categorical feature engineering
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class BorrowerFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):

        # Learn income quartiles from fitting data only
        self.incomeQuartiles_ = (
            X["MonthlyIncome"]
            .dropna()
            .quantile([0.25, 0.50, 0.75])
            .to_numpy()
        )

        return self

    def transform(self, X):

        X = X.copy()

        # Create income groups
        X["IncomeGroup"] = pd.cut(
            X["MonthlyIncome"],
            bins=[
                -np.inf,
                *self.incomeQuartiles_,
                np.inf
            ],
            labels=["Q1", "Q2", "Q3", "Q4"]
        )

        X["IncomeGroup"] = (
            X["IncomeGroup"]
            .cat.add_categories(["Missing"])
            .fillna("Missing")
        )

        # Create age groups
        X["AgeGroup"] = pd.cut(
            X["age"],
            bins=[0, 30, 45, 60, np.inf],
            labels=[
                "Under 30",
                "30-44",
                "45-59",
                "60+"
            ],
            right=False
        )

        return X