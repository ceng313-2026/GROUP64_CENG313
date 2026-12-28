import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
import xgboost as xgb


def compute_rmse(y_true_x, y_true_y, y_pred_x, y_pred_y) -> float:
    """Yarışmanın resmi değerlendirme metriği: 2 boyutlu Öklid mesafesi üzerinden RMSE."""
    squared_errors = (np.asarray(y_true_x) - np.asarray(y_pred_x)) ** 2 + (
        np.asarray(y_true_y) - np.asarray(y_pred_y)
    ) ** 2
    return float(np.sqrt(np.mean(squared_errors)))


def _invert_normalized_coords(df: pd.DataFrame, pred_x_norm, pred_y_norm):
    """Normalize edilen koordinatları orijinal NFL saha koordinatlarına geri çevirir."""
    if "is_flipped" in df.columns:
        is_flipped = df["is_flipped"].fillna(0).astype(bool).to_numpy()
    else:
        is_flipped = np.zeros(len(df), dtype=bool)
    pred_x = np.where(is_flipped, 120.0 - pred_x_norm, pred_x_norm)
    pred_y = np.where(is_flipped, 53.3 - pred_y_norm, pred_y_norm)
    return np.clip(pred_x, 0.0, 120.0), np.clip(pred_y, 0.0, 53.3)


class StationaryBaseline:
    """Baseline 1: Oyuncunun son gözlenen karede sabit kaldığını varsayar."""
    def predict(self, df: pd.DataFrame):
        return df["last_x"].fillna(60.0).values, df["last_y"].fillna(26.65).values


class KinematicBaseline:
    """Baseline 2: Fizik tabanlı sönümlü sabit hız ekstrapolasyonu."""
    def __init__(self, damping: float = 0.85):
        self.damping = damping

    def predict(self, df: pd.DataFrame):
        pred_x = df["last_x"].fillna(60.0).values + df["vx"].fillna(0.0).values * df["dt"].values * self.damping
        pred_y = df["last_y"].fillna(26.65).values + df["vy"].fillna(0.0).values * df["dt"].values * self.damping
        return np.clip(pred_x, 0.0, 120.0), np.clip(pred_y, 0.0, 53.3)


class RidgeTrajectoryBaseline:
    """Baseline 3: Ridge Regression ile (dx, dy) yer değiştirme tahmini."""
    def __init__(self, alpha: float = 10.0):
        self.model_x = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        self.model_y = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        self.feature_cols = [
            "last_s", "last_a", "vx", "vy", "dt",
            "dist_to_ball_land", "dx_to_ball", "dy_to_ball"
        ]

    def _build_features(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].copy().fillna(0.0)
        X["vx_dt"] = X["vx"] * X["dt"]
        X["vy_dt"] = X["vy"] * X["dt"]
        X["dx_ball_dt"] = X["dx_to_ball"] * X["dt"]
        X["dy_ball_dt"] = X["dy_to_ball"] * X["dt"]
        return X.values

    def fit(self, train_df: pd.DataFrame):
        clean = train_df.dropna(subset=["last_x", "last_y", "x", "y"])
        X = self._build_features(clean)
        target_dx = clean["x"].values - clean["last_x"].values
        target_dy = clean["y"].values - clean["last_y"].values
        self.model_x.fit(X, target_dx)
        self.model_y.fit(X, target_dy)
        return self

    def predict(self, df: pd.DataFrame):
        X = self._build_features(df)
        pred_dx = self.model_x.predict(X)
        pred_dy = self.model_y.predict(X)
        pred_x = np.clip(df["last_x"].fillna(60.0).values + pred_dx, 0.0, 120.0)
        pred_y = np.clip(df["last_y"].fillna(26.65).values + pred_dy, 0.0, 53.3)
        return pred_x, pred_y


class LightGBMTrajectoryModel:
    """
    Assignment 2 Model A: Normalize edilmiş koordinatlarda (dx_norm, dy_norm)
    yer değiştirmesini tahmin eden LightGBM modeli.
    """
    def __init__(self, feature_cols: list, params: dict = None):
        self.feature_cols = list(feature_cols)
        default_params = {
            "n_estimators": 1500,
            "learning_rate": 0.04,
            "num_leaves": 63,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "min_child_samples": 50,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self.model_x = lgb.LGBMRegressor(**self.params)
        self.model_y = lgb.LGBMRegressor(**self.params)

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None):
        tr = train_df.dropna(subset=["last_x_norm", "last_y_norm", "y_target_dx", "y_target_dy"])
        X_tr = tr[self.feature_cols]
        yx_tr = tr["y_target_dx"].values
        yy_tr = tr["y_target_dy"].values

        if val_df is not None:
            va = val_df.dropna(subset=["last_x_norm", "last_y_norm", "y_target_dx", "y_target_dy"])
            X_va = va[self.feature_cols]
            yx_va = va["y_target_dx"].values
            yy_va = va["y_target_dy"].values
            cbs = [lgb.early_stopping(50, verbose=False)]
            self.model_x.fit(X_tr, yx_tr, eval_set=[(X_va, yx_va)], callbacks=cbs)
            self.model_y.fit(X_tr, yy_tr, eval_set=[(X_va, yy_va)], callbacks=cbs)
        else:
            self.model_x.fit(X_tr, yx_tr)
            self.model_y.fit(X_tr, yy_tr)
        return self

    def predict(self, df: pd.DataFrame):
        X = df[self.feature_cols]
        pred_dx = self.model_x.predict(X)
        pred_dy = self.model_y.predict(X)
        px_norm = df["last_x_norm"].fillna(60.0).values + pred_dx
        py_norm = df["last_y_norm"].fillna(26.65).values + pred_dy
        return _invert_normalized_coords(df, px_norm, py_norm)


class XGBoostTrajectoryModel:
    """
    Assignment 2 Model B: Histogram tabanlı XGBoost Regressor modeli.
    """
    def __init__(self, feature_cols: list, params: dict = None):
        self.feature_cols = list(feature_cols)
        default_params = {
            "n_estimators": 1500,
            "learning_rate": 0.04,
            "max_depth": 7,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 20,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1,
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self.model_x = None
        self.model_y = None

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame = None):
        tr = train_df.dropna(subset=["last_x_norm", "last_y_norm", "y_target_dx", "y_target_dy"])
        X_tr = tr[self.feature_cols]
        yx_tr = tr["y_target_dx"].values
        yy_tr = tr["y_target_dy"].values

        fit_params = dict(self.params)
        if val_df is not None:
            fit_params["early_stopping_rounds"] = 50
            va = val_df.dropna(subset=["last_x_norm", "last_y_norm", "y_target_dx", "y_target_dy"])
            X_va = va[self.feature_cols]
            yx_va = va["y_target_dx"].values
            yy_va = va["y_target_dy"].values
            self.model_x = xgb.XGBRegressor(**fit_params)
            self.model_y = xgb.XGBRegressor(**fit_params)
            self.model_x.fit(X_tr, yx_tr, eval_set=[(X_va, yx_va)], verbose=False)
            self.model_y.fit(X_tr, yy_tr, eval_set=[(X_va, yy_va)], verbose=False)
        else:
            self.model_x = xgb.XGBRegressor(**fit_params)
            self.model_y = xgb.XGBRegressor(**fit_params)
            self.model_x.fit(X_tr, yx_tr, verbose=False)
            self.model_y.fit(X_tr, yy_tr, verbose=False)
        return self

    def predict(self, df: pd.DataFrame):
        X = df[self.feature_cols]
        pred_dx = self.model_x.predict(X)
        pred_dy = self.model_y.predict(X)
        px_norm = df["last_x_norm"].fillna(60.0).values + pred_dx
        py_norm = df["last_y_norm"].fillna(26.65).values + pred_dy
        return _invert_normalized_coords(df, px_norm, py_norm)


class EnsembleTrajectoryModel:
    """
    Assignment 2 Final Model: LightGBM ve XGBoost tahminlerini
    validation RMSE değerini minimize edecek şekilde ağırlıklı harmanlar.
    """
    def __init__(self, lgb_model: LightGBMTrajectoryModel, xgb_model: XGBoostTrajectoryModel):
        self.lgb_model = lgb_model
        self.xgb_model = xgb_model
        self.w_lgb = 0.5

    def fit_weights(self, val_df: pd.DataFrame):
        lgb_x, lgb_y = self.lgb_model.predict(val_df)
        xgb_x, xgb_y = self.xgb_model.predict(val_df)
        y_tx, y_ty = val_df["x"].values, val_df["y"].values

        best_w, best_rmse = 0.5, float("inf")
        for w in np.linspace(0.0, 1.0, 41):
            px = w * lgb_x + (1.0 - w) * xgb_x
            py = w * lgb_y + (1.0 - w) * xgb_y
            score = compute_rmse(y_tx, y_ty, px, py)
            if score < best_rmse:
                best_rmse = score
                best_w = float(w)
        self.w_lgb = best_w
        return best_w, best_rmse

    def predict(self, df: pd.DataFrame):
        lgb_x, lgb_y = self.lgb_model.predict(df)
        xgb_x, xgb_y = self.xgb_model.predict(df)
        px = self.w_lgb * lgb_x + (1.0 - self.w_lgb) * xgb_x
        py = self.w_lgb * lgb_y + (1.0 - self.w_lgb) * xgb_y
        return np.clip(px, 0.0, 120.0), np.clip(py, 0.0, 53.3)
