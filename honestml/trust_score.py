"""
honestml/trust_score.py
Calculates trust score (0-100) for ML models
"""


def calculate_trust_score(gap, cv_std, has_leaks, train_auc, test_auc, verbose=True):
    """
    Calculate trust score (0-100)
    
    Formula: Start at 100 → subtract penalties → add bonuses
    
    Parameters:
    -----------
    gap : float
        Train AUC - Test AUC (overfitting measure)
    cv_std : float
        Standard deviation of cross-validation scores
    has_leaks : bool
        Whether data leakage was detected
    train_auc : float
        Training AUC
    test_auc : float
        Test AUC
    verbose : bool
        Print detailed output
    
    Returns:
    --------
    tuple: (trust_score, penalties, bonuses)
    """
    
    trust_score = 100
    penalties = []
    bonuses = []
    
    # ========== PENALTIES ==========
    
    # 1. Data leakage penalty
    if has_leaks:
        trust_score -= 30
        penalties.append("Data leakage detected (-30)")
    
    # 2. Overfitting penalties
    if gap > 0.10:
        trust_score -= 25
        penalties.append(f"Severe overfitting: gap {gap:.3f} (-25)")
    elif gap > 0.05:
        trust_score -= 15
        penalties.append(f"Overfitting: gap {gap:.3f} (-15)")
    elif gap > 0.03:
        trust_score -= 8
        penalties.append(f"Moderate overfitting: gap {gap:.3f} (-8)")
    
    # 3. Stability penalties
    if cv_std > 0.05:
        trust_score -= 15
        penalties.append(f"High instability: std {cv_std:.3f} (-15)")
    elif cv_std > 0.03:
        trust_score -= 8
        penalties.append(f"Moderate instability: std {cv_std:.3f} (-8)")
    
    # ========== BONUSES ==========
    
    # 1. Stability bonus
    if cv_std < 0.02:
        trust_score += 5
        bonuses.append("Stable performance (+5)")
    
    # 2. Test performance bonus
    if test_auc > 0.85:
        trust_score += 5
        bonuses.append("Strong test performance (+5)")
    
    # 3. Ceiling bonus (minimal gap)
    if gap < 0.02:
        trust_score += 5
        bonuses.append("Ceiling reached (+5)")
    
    # Clamp between 0-100
    trust_score = max(0, min(100, trust_score))
    
    if verbose:
        print(f"   Trust Score: {trust_score}/100")
    
    return trust_score, penalties, bonuses