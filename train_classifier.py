"""
train_classifier.py
Train a simple classifier to predict which detected cycles are likely executable (binary label).
We use the detector output and label simulated outcomes (e.g., pnl_pct > threshold => executable).
Saves a model that can be loaded by a pipeline to prioritize opportunities.

Usage:
    python train_classifier.py --detected tri_arb_results.pkl --out model.pkl
"""

import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib

def extract_features_label(found_log, pnl_thresh=1e-4):
    """
    Build feature matrix X and label y from detection log:
    features: est_profit, spreads for pairs, implied latency (mock), volatility (mock)
    label: 1 if simulator pnl_pct > pnl_thresh else 0
    """
    rows = []
    for ev in found_log:
        cycle = ev["cycle"]
        est_profit = ev["profit_est"]
        sim = ev["exec_sim"]
        # extract pair spreads mock from sim or set features
        pnl_pct = sim.get("pnl_pct", 0) if sim.get("executed", False) else 0.0
        label = int(pnl_pct > pnl_thresh)
        # make synthetic features for demo: est_profit, absolute profit, dummy latency
        latency = np.random.uniform(0.0001, 0.005)  # seconds
        volatility = np.random.uniform(0.0001, 0.001)
        rows.append({"est_profit": est_profit, "latency": latency, "vol": volatility, "label": label})
    df = pd.DataFrame(rows)
    df = df.dropna()
    X = df[["est_profit", "latency", "vol"]].values
    y = df["label"].values
    return X, y

def main(args):
    with open(args.detected, "rb") as f:
        data = pickle.load(f)
    found = data.get("found", [])
    if len(found) == 0:
        print("[train] No detected events in file. Run tri_arb.py first.")
        return
    X, y = extract_features_label(found, pnl_thresh=args.pnl_thresh)
    if len(X) < 10:
        print("[train] Too few samples to train. Found:", len(X))
        return
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))>1 else None)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:,1] if hasattr(clf, "predict_proba") else None
    print("[train] Classification report:\n", classification_report(y_test, preds))
    if probs is not None:
        print("[train] ROC-AUC:", roc_auc_score(y_test, probs))
    joblib.dump(clf, args.out)
    print(f"[train] Saved model to {args.out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detected", default="tri_arb_results.pkl", help="Pickle with detection results")
    parser.add_argument("--out", default="tri_arb_classifier.pkl")
    parser.add_argument("--pnl_thresh", type=float, default=1e-4)
    args = parser.parse_args()
    main(args)