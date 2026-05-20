"""
honestml/audit.py
Main orchestrator for HonestML audit
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from .leakage import detect_leaks
from .trust_score import calculate_trust_score


def audit_model(df, target_col, verbose=True):
    """
    Complete ML model audit
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Your dataset
    target_col : str
        Name of target column
    verbose : bool
        Print detailed output
    
    Returns:
    --------
    dict : {
        'trust_score': int,
        'verdict': str,
        'train_auc': float,
        'test_auc': float,
        'gap': float,
        'cv_mean': float,
        'cv_std': float,
        'leaks': list,
        'penalties': list,
        'bonuses': list
    }
    """
    
    if verbose:
        print("="*60)
        print("HONESTML AUDIT v1.0")
        print("="*60)
    
    # Step 1: Detect leaks
    if verbose:
        print("\n[1/5] Scanning for data leaks...")
    leaks = detect_leaks(df, target_col, verbose)
    
    # Step 2: Prepare data
    X, y = _prepare_data(df, target_col)
    
    # Step 3: Train and evaluate
    if verbose:
        print("\n[2/5] Training model...")
    train_auc, test_auc, gap = _train_and_evaluate(X, y, verbose)
    
    # Step 4: Check stability
    if verbose:
        print("\n[3/5] Checking stability...")
    cv_mean, cv_std = _check_stability(X, y, verbose)
    
    # Step 5: Calculate trust score
    if verbose:
        print("\n[4/5] Calculating trust score...")
    trust_score, penalties, bonuses = calculate_trust_score(
        gap, cv_std, len(leaks) > 0, train_auc, test_auc, verbose
    )
    
    # Step 6: Generate verdict
    if verbose:
        print("\n[5/5] Generating verdict...")
    verdict = _get_verdict(trust_score)
    
    # Step 7: Print final results
    if verbose:
        print("\n" + "="*60)
        print("FINAL RESULTS")
        print("="*60)
        print(f"Trust Score: {trust_score}/100")
        print(f"Verdict: {verdict}")
        print(f"Train AUC: {train_auc:.4f}")
        print(f"Test AUC: {test_auc:.4f}")
        print(f"Gap: {gap:.4f}")
        print(f"CV Mean: {cv_mean:.4f}")
        print(f"CV Std: {cv_std:.4f}")
    
    return {
        'trust_score': trust_score,
        'verdict': verdict,
        'train_auc': round(train_auc, 4),
        'test_auc': round(test_auc, 4),
        'gap': round(gap, 4),
        'cv_mean': round(cv_mean, 4),
        'cv_std': round(cv_std, 4),
        'leaks': leaks,
        'penalties': penalties,
        'bonuses': bonuses
    }


def _prepare_data(df, target_col):
    """Prepare features and target for training"""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Encode categorical columns
    for col in X.columns:
        if X[col].dtype == 'object':
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
    
    # Fill missing values
    X = X.fillna(X.median())
    y = y.fillna(0)
    
    return X, y


def _train_and_evaluate(X, y, verbose):
    """Train model and calculate train/test AUC"""
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = XGBClassifier(
        n_estimators=100, 
        max_depth=4, 
        random_state=42, 
        verbosity=0
    )
    model.fit(X_train, y_train)
    
    train_pred = model.predict_proba(X_train)[:, 1]
    test_pred = model.predict_proba(X_test)[:, 1]
    
    train_auc = roc_auc_score(y_train, train_pred)
    test_auc = roc_auc_score(y_test, test_pred)
    gap = train_auc - test_auc
    
    if verbose:
        print(f"   Train AUC: {train_auc:.4f}")
        print(f"   Test AUC: {test_auc:.4f}")
        print(f"   Gap: {gap:.4f}")
    
    return train_auc, test_auc, gap


def _check_stability(X, y, verbose):
    """Check model stability via cross-validation"""
    
    model = XGBClassifier(
        n_estimators=100, 
        max_depth=4, 
        random_state=42, 
        verbosity=0
    )
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
    
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    
    if verbose:
        print(f"   CV Mean: {cv_mean:.4f}")
        print(f"   CV Std: {cv_std:.4f}")
    
    return cv_mean, cv_std


def _get_verdict(score):
    """Convert trust score to business verdict"""
    
    if score >= 80:
        return "GREEN - SAFE TO DEPLOY"
    elif score >= 60:
        return "YELLOW - DEPLOY WITH MONITORING"
    else:
        return "RED - HIGH RISK - DO NOT DEPLOY"