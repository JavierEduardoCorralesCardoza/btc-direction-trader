"""
Direction Predictor for BTC 5-minute price movement.
Uses features from 1m klines and order book to predict Up/Down/Flat.
"""

import os
import sys
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import joblib
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from binance_feed import (
    calculate_order_book_imbalance,
    get_klines_last_30_days,
    get_order_book,
)
from config import get_config

# Load configuration
_predictor_config = get_config("predictor")
_models_config = get_config("models")

# Constants from config
MODEL_PATH = _predictor_config.get("model_path", "models/direction_model.pkl")
THRESHOLD_PCT = _predictor_config.get("flat_threshold_pct", 0.0005)
PREDICTION_HORIZON = _predictor_config.get("prediction_horizon_minutes", 5)
LOOKBACK_WINDOWS = _predictor_config.get("lookback_windows", [5, 15, 30, 60, 120])
MOMENTUM_PERIODS = _predictor_config.get("momentum_periods", [3, 5, 10])
RSI_PERIODS = _predictor_config.get("rsi_periods", [7, 14, 21])
MACD_FAST = _predictor_config.get("macd_fast", 12)
MACD_SLOW = _predictor_config.get("macd_slow", 26)
MACD_SIGNAL = _predictor_config.get("macd_signal", 9)
BOLLINGER_PERIOD = _predictor_config.get("bollinger_period", 20)
BOLLINGER_STD_DEV = _predictor_config.get("bollinger_std_dev", 2.0)
VALIDATION_SPLIT = _predictor_config.get("validation_split", 0.2)

# Model hyperparameters from config
LR_PARAMS = _models_config.get(
    "logistic_regression",
    {
        "max_iter": 1000,
        "class_weight": "balanced",
        "random_state": 42,
    },
)
RF_PARAMS = _models_config.get(
    "random_forest",
    {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    },
)
XGB_PARAMS = _models_config.get(
    "xgboost",
    {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "n_jobs": -1,
        "eval_metric": "mlogloss",
        "objective": "multi:softprob",
        "num_class": 3,
    },
)


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI indicator."""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_macd(
    prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate MACD, signal line, and histogram."""
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    histogram = macd - signal_line
    return macd, signal_line, histogram


def calculate_bollinger_bands(
    prices: pd.Series, period: int = 20, std_dev: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate Bollinger Bands: upper, middle, lower."""
    middle = prices.rolling(window=period).mean()
    std = prices.rolling(window=period).std()
    upper = middle + (std * std_dev)
    lower = middle - (std * std_dev)
    return upper, middle, lower


def calculate_vwap(df: pd.DataFrame) -> pd.Series:
    """Calculate VWAP (Volume Weighted Average Price)."""
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    vwap = (typical_price * df["volume"]).cumsum() / df["volume"].cumsum()
    return vwap


def calculate_volume_delta(df: pd.DataFrame) -> pd.Series:
    """Calculate volume delta (buy volume - sell volume)."""
    buy_volume = df["taker_buy_volume"]
    sell_volume = df["volume"] - df["taker_buy_volume"]
    return buy_volume - sell_volume


def build_features(df: pd.DataFrame, order_book_imbalance: float = 0.0) -> pd.DataFrame:
    """
    Build feature matrix from 1m OHLCV data.

    Args:
        df: DataFrame with OHLCV data
        order_book_imbalance: Current order book imbalance

    Returns:
        DataFrame with features
    """
    features = pd.DataFrame(index=df.index)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Returns
    features["return_1m"] = close.pct_change()
    features["return_5m"] = close.pct_change(5)
    features["return_15m"] = close.pct_change(15)
    features["return_30m"] = close.pct_change(30)
    features["return_60m"] = close.pct_change(60)

    # Log returns
    features["log_return_1m"] = np.log(close / close.shift(1))
    features["log_return_5m"] = np.log(close / close.shift(5))

    # RSI at multiple periods from config
    for period in RSI_PERIODS:
        features[f"rsi_{period}"] = calculate_rsi(close, period)

    # MACD from config
    macd, signal, hist = calculate_macd(close, fast=MACD_FAST, slow=MACD_SLOW, signal=MACD_SIGNAL)
    features["macd"] = macd
    features["macd_signal"] = signal
    features["macd_hist"] = hist

    # Bollinger Bands from config
    bb_upper, bb_middle, bb_lower = calculate_bollinger_bands(
        close, period=BOLLINGER_PERIOD, std_dev=BOLLINGER_STD_DEV
    )
    features["bb_upper"] = bb_upper
    features["bb_middle"] = bb_middle
    features["bb_lower"] = bb_lower
    features["bb_width"] = (bb_upper - bb_lower) / bb_middle
    features["bb_position"] = (close - bb_lower) / (bb_upper - bb_lower)

    # VWAP deviation
    vwap = calculate_vwap(df)
    features["vwap"] = vwap
    features["vwap_deviation"] = (close - vwap) / vwap

    # Volume features
    features["volume_delta"] = calculate_volume_delta(df)
    features["volume_ma_5"] = volume.rolling(5).mean()
    features["volume_ma_15"] = volume.rolling(15).mean()
    features["volume_ratio"] = volume / features["volume_ma_5"]
    features["buy_volume_ratio"] = df["taker_buy_volume"] / volume

    # Volatility using lookback windows from config
    for window in LOOKBACK_WINDOWS:
        if window <= 60:  # Only use reasonable windows for volatility
            features[f"volatility_{window}m"] = close.pct_change().rolling(window).std()

    # Price position relative to recent range using lookback windows from config
    for window in LOOKBACK_WINDOWS:
        if window <= 120:  # Reasonable limit
            rolling_high = high.rolling(window).max()
            rolling_low = low.rolling(window).min()
            features[f"price_position_{window}m"] = (close - rolling_low) / (
                rolling_high - rolling_low
            )

    # Order book imbalance (same for all rows, but useful as feature)
    features["ob_imbalance"] = order_book_imbalance

    # Time features
    features["hour"] = df.index.hour
    features["minute"] = df.index.minute
    features["day_of_week"] = df.index.dayofweek

    # Momentum using momentum_periods from config
    for window in MOMENTUM_PERIODS:
        features[f"momentum_{window}"] = close.pct_change(window)

    return features


def create_target(
    df: pd.DataFrame, horizon: int = PREDICTION_HORIZON, threshold: float = THRESHOLD_PCT
) -> pd.Series:
    """
    Create target variable: 1=Up, 0=Flat, -1=Down based on future price movement.

    Args:
        df: DataFrame with close prices
        horizon: Minutes ahead to predict (default from config)
        threshold: Minimum % change to classify as Up/Down (default from config)

    Returns:
        Series with target values (-1, 0, 1)
    """
    future_return = df["close"].shift(-horizon) / df["close"] - 1

    target = pd.Series(0, index=df.index)
    target[future_return > threshold] = 1  # Up
    target[future_return < -threshold] = -1  # Down
    target[(future_return >= -threshold) & (future_return <= threshold)] = 0  # Flat

    return target


def prepare_training_data(
    klines: list[dict],
    order_book_imbalance: float = 0.0,
    horizon: int = PREDICTION_HORIZON,
    threshold: float = THRESHOLD_PCT,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features and target for training.

    Returns:
        X: Feature matrix, y: Target vector
    """
    df = pd.DataFrame(klines)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")
    df.set_index("timestamp", inplace=True)
    df = df[
        [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trades",
            "taker_buy_volume",
            "taker_buy_quote_volume",
        ]
    ]

    features = build_features(df, order_book_imbalance)
    target = create_target(df, horizon, threshold)

    # Align and drop NaN
    valid_idx = features.dropna().index.intersection(target.dropna().index)
    X = features.loc[valid_idx]
    y = target.loc[valid_idx]

    return X, y


class DirectionPredictor:
    """Ensemble direction predictor with multiple models."""

    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.scalers: dict[str, Any] = {}
        self.best_model_name: str | None = None
        self.best_sharpe: float = -np.inf
        self.feature_names: list[str] | None = None

    def train_logistic_regression(self, X: pd.DataFrame, y: pd.Series) -> Pipeline:
        """Train Logistic Regression with scaling."""
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(**LR_PARAMS))])
        pipe.fit(X, y)
        return pipe

    def train_random_forest(self, X: pd.DataFrame, y: pd.Series) -> RandomForestClassifier:
        """Train Random Forest."""
        rf = RandomForestClassifier(**RF_PARAMS)
        rf.fit(X, y)
        return rf

    def train_xgboost(self, X: pd.DataFrame, y: pd.Series) -> xgb.XGBClassifier | Any:
        """Train XGBoost."""
        # Map labels -1,0,1 to 0,1,2 for XGBoost
        y_mapped = y.map({-1: 0, 0: 1, 1: 2})

        # Determine actual number of classes in training data
        unique_classes = y_mapped.unique()
        n_classes = len(unique_classes)

        # Create params
        params = XGB_PARAMS.copy()

        # If only 2 classes, use binary objective
        if n_classes == 2:
            params["objective"] = "binary:logistic"
            # For binary, we need to map to 0,1
            y_mapped = (y_mapped > 0).astype(int)
            # Check again after binary mapping
            unique_classes = y_mapped.unique()
            n_classes = len(unique_classes)
        else:
            params["objective"] = "multi:softprob"

        # Handle edge case: only 1 class in training data (after any mapping)
        if n_classes == 1:
            # Create a dummy classifier that always predicts the single class
            from sklearn.dummy import DummyClassifier

            dummy = DummyClassifier(strategy="constant", constant=unique_classes[0])
            dummy.fit(X, y_mapped)
            # Wrap to have classes_ attribute like XGBoost
            dummy.classes_ = unique_classes
            return dummy

        params["num_class"] = n_classes
        xgb_clf = xgb.XGBClassifier(**params)
        xgb_clf.fit(X, y_mapped)
        return xgb_clf

    def predict_proba(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Get prediction probabilities from all models, normalized to 3 classes (-1, 0, 1)."""
        probas = {}

        # Logistic Regression
        if "logistic" in self.models:
            probas["logistic"] = self.models["logistic"].predict_proba(X)

        # Random Forest
        if "rf" in self.models:
            probas["rf"] = self.models["rf"].predict_proba(X)

        # XGBoost - normalize to 3 classes
        if "xgb" in self.models:
            xgb_proba = self.models["xgb"].predict_proba(X)
            xgb_classes = self.models["xgb"].classes_

            if xgb_proba.shape[1] == 2:
                # Binary: map to 3-class format
                # Create 3-column array: [P(Down), P(Flat), P(Up)]
                normalized = np.zeros((X.shape[0], 3))
                for i, cls in enumerate(xgb_classes):
                    # cls is 0 or 1 (mapped from original -1,0,1)
                    orig_cls = {0: -1, 1: 0, 2: 1}.get(cls, 0)
                    idx = orig_cls + 1  # -1->0, 0->1, 1->2
                    normalized[:, idx] = xgb_proba[:, i]
                probas["xgb"] = normalized
            else:
                probas["xgb"] = xgb_proba

        return probas

    def predict_ensemble(self, X: pd.DataFrame, method: str = "weighted") -> np.ndarray:
        """
        Ensemble prediction.
        method: 'weighted' (by validation performance), 'majority', 'average'
        """
        probas = self.predict_proba(X)

        if not probas:
            raise ValueError("No trained models available")

        if method == "average":
            # Simple average of probabilities
            avg_proba: np.ndarray = np.mean(list(probas.values()), axis=0)
            result: np.ndarray = np.argmax(avg_proba, axis=1) - 1  # Map back to -1,0,1
            return result

        elif method == "majority":
            # Majority vote
            preds = np.array([np.argmax(p, axis=1) for p in probas.values()])
            # Map 0,1,2 back to -1,0,1
            preds = preds - 1
            # Majority vote
            from scipy import stats

            mode_result = stats.mode(preds, axis=0)
            majority_result: np.ndarray = mode_result.mode.flatten()
            return majority_result

        else:  # weighted
            # Weight by model performance (to be set after evaluation)
            weights = getattr(self, "model_weights", dict.fromkeys(probas.keys(), 1.0))
            weighted_sum: np.ndarray = sum(probas[k] * weights.get(k, 1.0) for k in probas)
            weighted_result: np.ndarray = np.argmax(weighted_sum, axis=1) - 1
            return weighted_result

    def evaluate_model(
        self, model: Any, X: pd.DataFrame, y: pd.Series, model_name: str
    ) -> dict[str, float]:
        """Evaluate model and return metrics."""
        if model_name == "xgb":
            # XGBoost: handle both binary and multi-class
            y_pred_proba = model.predict_proba(X)
            if y_pred_proba.shape[1] == 2:
                # Binary classification (0, 1) -> map to original labels
                # Classes are 0 and 1 (from y_mapped > 0), original labels were 0 and 1 (Flat and Up)
                # or -1 and 0 (Down and Flat). We need to infer from training.
                y_pred_mapped = np.argmax(y_pred_proba, axis=1)
                # Check which classes were present in training
                classes = model.classes_
                # Map 0->first class, 1->second class
                class_map = {0: classes[0], 1: classes[1]}
                y_pred = (
                    pd.Series(y_pred_mapped, index=y.index).map(class_map).map({0: -1, 1: 0, 2: 1})
                )
            else:
                # Multi-class (3 classes)
                y_pred_mapped = np.argmax(y_pred_proba, axis=1)
                y_pred = pd.Series(y_pred_mapped, index=y.index).map({0: -1, 1: 0, 2: 1})
        else:
            y_pred = pd.Series(model.predict(X), index=y.index)

        accuracy = accuracy_score(y, y_pred)

        # Simulated PnL and Sharpe
        # Assume we bet on predicted direction with 1 unit
        # Win = 1, Loss = -1, Flat = 0 (no bet)
        returns = pd.Series(0, index=y.index)
        for i in range(len(y)):
            if y_pred.iloc[i] == 1 and y.iloc[i] == 1:
                returns.iloc[i] = 1
            elif y_pred.iloc[i] == -1 and y.iloc[i] == -1:
                returns.iloc[i] = 1
            elif y_pred.iloc[i] == 1 and y.iloc[i] == -1:
                returns.iloc[i] = -1
            elif y_pred.iloc[i] == -1 and y.iloc[i] == 1:
                returns.iloc[i] = -1
            # Flat predictions or correct Flat = 0

        sharpe = (
            returns.mean() / returns.std() * np.sqrt(252 * 24 * 60 / 5) if returns.std() > 0 else 0
        )

        return {
            "accuracy": accuracy,
            "sharpe": sharpe,
            "mean_return": returns.mean(),
            "std_return": returns.std(),
        }

    def train_all(self, X: pd.DataFrame, y: pd.Series) -> dict[str, dict[str, Any]]:
        """Train all models and evaluate."""
        print(f"Training on {len(X)} samples with {X.shape[1]} features...")
        self.feature_names = list(X.columns)

        # Split: use validation_split from config (e.g., 0.2 means last 20% for validation)
        split_idx = int(len(X) * (1 - VALIDATION_SPLIT))
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        results: dict[str, dict[str, Any]] = {}

        # Logistic Regression
        print("Training Logistic Regression...")
        self.models["logistic"] = self.train_logistic_regression(X_train, y_train)
        results["logistic"] = self.evaluate_model(self.models["logistic"], X_val, y_val, "logistic")
        print(
            f"  Logistic: Acc={results['logistic']['accuracy']:.4f}, Sharpe={results['logistic']['sharpe']:.4f}"
        )

        # Random Forest
        print("Training Random Forest...")
        self.models["rf"] = self.train_random_forest(X_train, y_train)
        results["rf"] = self.evaluate_model(self.models["rf"], X_val, y_val, "rf")
        print(f"  RF: Acc={results['rf']['accuracy']:.4f}, Sharpe={results['rf']['sharpe']:.4f}")

        # XGBoost
        print("Training XGBoost...")
        self.models["xgb"] = self.train_xgboost(X_train, y_train)
        results["xgb"] = self.evaluate_model(self.models["xgb"], X_val, y_val, "xgb")
        print(f"  XGB: Acc={results['xgb']['accuracy']:.4f}, Sharpe={results['xgb']['sharpe']:.4f}")

        # Set ensemble weights based on Sharpe
        sharpe_scores: dict[str, float] = {k: max(v["sharpe"], 0.01) for k, v in results.items()}
        total = sum(sharpe_scores.values())
        self.model_weights = {k: v / total for k, v in sharpe_scores.items()}

        # Evaluate ensemble
        ensemble_preds = self.predict_ensemble(X_val, method="weighted")
        ensemble_acc = accuracy_score(y_val, ensemble_preds)

        # Ensemble Sharpe
        ensemble_returns = pd.Series(0, index=y_val.index)
        for i in range(len(y_val)):
            if ensemble_preds[i] == 1 and y_val.iloc[i] == 1:
                ensemble_returns.iloc[i] = 1
            elif ensemble_preds[i] == -1 and y_val.iloc[i] == -1:
                ensemble_returns.iloc[i] = 1
            elif ensemble_preds[i] == 1 and y_val.iloc[i] == -1:
                ensemble_returns.iloc[i] = -1
            elif ensemble_preds[i] == -1 and y_val.iloc[i] == 1:
                ensemble_returns.iloc[i] = -1

        ensemble_sharpe = (
            ensemble_returns.mean() / ensemble_returns.std() * np.sqrt(252 * 24 * 60 / 5)
            if ensemble_returns.std() > 0
            else 0
        )

        results["ensemble"] = {
            "accuracy": ensemble_acc,
            "sharpe": ensemble_sharpe,
            "weights": self.model_weights,
        }
        print(f"  Ensemble: Acc={ensemble_acc:.4f}, Sharpe={ensemble_sharpe:.4f}")
        print(f"  Weights: {self.model_weights}")

        # Select best model by Sharpe
        best_model = max(results, key=lambda k: results[k]["sharpe"])
        self.best_model_name = best_model
        self.best_sharpe = results[best_model]["sharpe"]

        print(f"\nBest model: {best_model} (Sharpe={self.best_sharpe:.4f})")

        return results

    def save(self, path: str = MODEL_PATH) -> None:
        """Save the predictor to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data: dict[str, Any] = {
            "models": self.models,
            "best_model_name": self.best_model_name,
            "best_sharpe": self.best_sharpe,
            "model_weights": getattr(self, "model_weights", {}),
            "feature_names": self.feature_names,
        }
        joblib.dump(data, path)
        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str = MODEL_PATH) -> "DirectionPredictor":
        """Load predictor from disk."""
        data = joblib.load(path)
        predictor = cls()
        predictor.models = data["models"]
        predictor.best_model_name = data["best_model_name"]
        predictor.best_sharpe = data["best_sharpe"]
        predictor.model_weights = data.get("model_weights", {})
        predictor.feature_names = data.get("feature_names")
        return predictor

    def predict_live(self, df: pd.DataFrame, order_book_imbalance: float = 0.0) -> dict[str, Any]:
        """
        Make prediction on latest data.

        Returns:
            Dict with prediction, confidence, and model details
        """
        features = build_features(df, order_book_imbalance)

        # Get latest row (most recent complete candle)
        latest = features.iloc[[-1]]

        # Align features
        if self.feature_names:
            missing = set(self.feature_names) - set(latest.columns)
            if missing:
                raise ValueError(f"Missing features: {missing}")
            latest = latest[self.feature_names]

        # Fill any NaN with 0
        latest = latest.fillna(0)

        # Get predictions from all models
        probas = self.predict_proba(latest)

        # Best model prediction
        best_pred = None
        if self.best_model_name in probas:
            best_pred_idx = np.argmax(probas[self.best_model_name][0])
            best_pred = best_pred_idx - 1

        # Confidence (max probability)
        ensemble_probas: dict[int, float] = {}
        for name, proba in probas.items():
            weight = self.model_weights.get(name, 1.0)
            for i, p in enumerate(proba[0]):
                cls = i - 1
                ensemble_probas[cls] = ensemble_probas.get(cls, 0.0) + p * weight

        confidence = max(ensemble_probas.values()) if ensemble_probas else 0.0
        predicted_class = int(
            max(ensemble_probas, key=lambda k: ensemble_probas[k]) if ensemble_probas else 0
        )

        direction_map = {-1: "DOWN", 0: "FLAT", 1: "UP"}

        best_model_dir = "N/A"
        if best_pred is not None:
            best_model_dir = direction_map.get(int(best_pred), "UNKNOWN")

        return {
            "prediction": predicted_class,
            "direction": direction_map.get(predicted_class, "UNKNOWN"),
            "confidence": confidence,
            "best_model": self.best_model_name,
            "best_model_pred": best_pred,
            "best_model_dir": best_model_dir,
            "all_probabilities": ensemble_probas,
            "individual_probas": {k: v[0].tolist() for k, v in probas.items()},
            "timestamp": datetime.now().isoformat(),
        }


def run_backtest(klines: list[dict], order_book_imbalance: float = 0.0) -> dict[str, Any]:
    """Run full backtest and return results."""
    print("Preparing training data...")
    X, y = prepare_training_data(klines, order_book_imbalance)

    print(f"Data shape: X={X.shape}, y={y.shape}")
    print(f"Class distribution:\n{y.value_counts().sort_index()}")

    predictor = DirectionPredictor()
    results = predictor.train_all(X, y)
    predictor.save()

    # Full period evaluation
    print("\n--- Full Period Evaluation ---")
    full_results = {}
    for name in ["logistic", "rf", "xgb", "ensemble"]:
        if name == "ensemble":
            preds = predictor.predict_ensemble(X, method="weighted")
        elif name in predictor.models:
            if name == "xgb":
                # Handle binary or multi-class XGBoost
                model = predictor.models[name]
                pred_mapped = model.predict(X)
                classes = model.classes_
                if len(classes) == 2:
                    # Binary: map back to original labels
                    class_map = {0: classes[0], 1: classes[1]}
                    preds = pd.Series(pred_mapped).map(class_map).map({0: -1, 1: 0, 2: 1}).values
                else:
                    preds = pd.Series(pred_mapped).map({0: -1, 1: 0, 2: 1}).values
            else:
                preds = predictor.models[name].predict(X)
        else:
            continue

        acc = accuracy_score(y, preds)
        print(f"{name}: Accuracy={acc:.4f}")
        full_results[name] = {"accuracy": acc}

    return {
        "validation_results": results,
        "full_results": full_results,
        "best_model": predictor.best_model_name,
        "best_sharpe": predictor.best_sharpe,
        "n_samples": len(X),
        "n_features": X.shape[1],
    }


if __name__ == "__main__":
    print("Fetching 30 days of 1m klines from Binance...")
    klines = get_klines_last_30_days("1m")
    print(f"Got {len(klines)} klines")

    print("Fetching order book...")
    ob = get_order_book(limit=20)
    imbalance = calculate_order_book_imbalance(ob)
    print(f"Order book imbalance: {imbalance:.4f}")

    print("\nRunning backtest...")
    results = run_backtest(klines, imbalance)

    print("\n=== BACKTEST SUMMARY ===")
    print(f"Best model: {results['best_model']}")
    print(f"Best Sharpe: {results['best_sharpe']:.4f}")
    print(f"Samples: {results['n_samples']}")
    print(f"Features: {results['n_features']}")
