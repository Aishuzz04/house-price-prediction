"""
L&T EduTech - Project 1: House Price Prediction with Regression and Ensemble Methods
Trains and evaluates Linear, Ridge, Lasso, Random Forest, and Gradient Boosting models,
generates EDA and comparison plots, and saves the best-performing pipeline.
"""
import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join("data", "housing_data.csv")
MODEL_DIR = "models"
PLOT_DIR = os.path.join("static", "plots")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def load_and_engineer_features(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Impute raw missing values before derived feature engineering
    for col in ["bathrooms", "year_built", "distance_to_transit_km"]:
        df[col] = df[col].fillna(df[col].median())

    # Feature engineering
    df["house_age"] = 2026 - df["year_built"]
    df["area_per_bedroom"] = np.round(df["area_sqft"] / df["bedrooms"], 1)
    df["total_rooms"] = df["bedrooms"] + df["bathrooms"]
    return df


def generate_eda_plots(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=180)
    sns.histplot(df["price_usd"] / 1000, bins=30, kde=True, color="#1E3A5F", ax=axes[0])
    axes[0].set_title("House Price Distribution")
    axes[0].set_xlabel("Price ($ Thousands)")

    sns.boxplot(data=df, x="location_tier", y=df["price_usd"] / 1000,
                order=["Suburban", "Urban", "Prime"], ax=axes[1])
    axes[1].set_title("Price by Location Tier")
    axes[1].set_ylabel("Price ($ Thousands)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "eda_price_dist.png"))
    plt.close()

    num_cols = [
        "price_usd", "area_sqft", "bedrooms", "bathrooms", "stories",
        "parking_spaces", "house_age", "has_amenities", "distance_to_transit_km", "total_rooms"
    ]
    fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "eda_corr_heatmap.png"))
    plt.close()


def train_and_evaluate():
    df = load_and_engineer_features(DATA_PATH)
    generate_eda_plots(df)

    X = df.drop(columns=["price_usd", "year_built"])
    y = df["price_usd"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    numeric_features = [
        "area_sqft", "bedrooms", "bathrooms", "stories", "parking_spaces",
        "has_amenities", "distance_to_transit_km", "house_age", "area_per_bedroom", "total_rooms"
    ]
    categorical_features = ["location_tier", "furnishing_status"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), numeric_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=15.0, random_state=42),
        "Lasso Regression": Lasso(alpha=250.0, max_iter=5000, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42),
    }

    results = {}
    best_name, best_pipe, best_rmse = None, None, float("inf")

    for name, reg in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", reg)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        results[name] = {"RMSE": round(rmse, 2), "MAE": round(mae, 2), "R2": round(r2, 4)}
        print(f"{name:20s} | RMSE: ${rmse:,.2f} | MAE: ${mae:,.2f} | R2: {r2:.4f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_pipe = pipe

    joblib.dump(best_pipe, os.path.join(MODEL_DIR, "best_model.joblib"))
    meta = {"best_model": best_name, "metrics": results}
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved best model: {best_name} -> models/best_model.joblib")


if __name__ == "__main__":
    train_and_evaluate()
