"""
HonestML - ML Reliability Toolkit

Audit your ML models for:
- Data leakage
- Overfitting
- Instability

Get:
- Trust Score (0-100)
- Deployment Verdict (GREEN/YELLOW/RED)
"""

from .audit import audit_model
from .leakage import detect_leaks
from .trust_score import calculate_trust_score

__version__ = "1.0.0"
__author__ = "Bestie"