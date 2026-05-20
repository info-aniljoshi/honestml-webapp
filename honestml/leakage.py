"""
honestml/leakage.py
Detects data leakage in datasets
"""

import pandas as pd
import numpy as np


def detect_leaks(df, target_col, verbose=True):
    """
    Detect potential data leakage in dataset
    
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
    list : Suspicious column names
    """
    
    suspicious = []
    
    # 1. Check for ID-like columns
    id_keywords = ['id', 'customer', 'user', 'row', 'index', 'transaction', 'order']
    
    for col in df.columns:
        if col == target_col:
            continue
        
        if any(kw in col.lower() for kw in id_keywords):
            if df[col].nunique() > 0.9 * len(df):
                suspicious.append(col)
                if verbose:
                    print(f"   ID-like column: {col}")
    
    # 2. Check for constant columns
    for col in df.columns:
        if col == target_col:
            continue
        
        if df[col].nunique() <= 1:
            suspicious.append(col)
            if verbose:
                print(f"   Constant column: {col}")
    
    # 3. Check for perfect correlations with target
    for col in df.columns:
        if col == target_col:
            continue
        
        if df[col].dtype in ['int64', 'float64']:
            corr = abs(df[[col, target_col]].corr().iloc[0, 1])
            if corr > 0.95:
                suspicious.append(col)
                if verbose:
                    print(f"   High correlation with target: {col}")
    
    # 4. Check for future leakage keywords
    future_keywords = ['duration', 'future', 'next', 'after', 'later', 'pdays', 'previous']
    
    for col in df.columns:
        if col == target_col:
            continue
        
        if any(kw in col.lower() for kw in future_keywords):
            suspicious.append(col)
            if verbose:
                print(f"   Future leakage candidate: {col}")
    
    # Remove duplicates
    suspicious = list(set(suspicious))
    
    if verbose and not suspicious:
        print("   No obvious leaks detected")
    
    return suspicious