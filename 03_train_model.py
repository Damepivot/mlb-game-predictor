import pandas as pd
import pickle
import os
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import GradientBoostingClassifier

DATA_PATH  = os.path.join(os.path.dirname(__file__), "data", "games.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "predictor.pkl")

FEATURES = [
    "away_era", "away_fip", "away_era_fip_gap", "away_k_pct", "away_gs",
    "home_era", "home_fip", "home_era_fip_gap", "home_k_pct", "home_gs",
    "era_diff", "fip_diff", "k_pct_diff",
    "away_ops", "home_ops", "ops_diff",
    "away_team_k_pct", "home_team_k_pct",
    "away_p_vs_home_lineup_k", "home_p_vs_away_lineup_k",
    "away_last10_winpct", "home_last10_winpct", "form_diff",
]


def train():
    df = pd.read_csv(DATA_PATH).dropna(subset=FEATURES + ["home_win"])
    print(f"{len(df)} games loaded.")

    X, y = df[FEATURES], df["home_win"]

    # Chronological split — newer games held out for evaluation
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    preds = model.predict(X_test_s)
    print(f"Accuracy: {accuracy_score(y_test, preds):.1%}\n")
    print(classification_report(y_test, preds, target_names=["Away Win", "Home Win"]))

    importances = pd.Series(model.feature_importances_, index=FEATURES)
    print("Top 10 features:")
    print(importances.sort_values(ascending=False).head(10).to_string())

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler, "features": FEATURES}, f)
    print(f"\nModel saved.")


if __name__ == "__main__":
    train()
