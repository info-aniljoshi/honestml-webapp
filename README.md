# HonestML - ML Reliability Toolkit

## What is HonestML?

HonestML audits your machine learning models **BEFORE deployment** to catch:
- 🔴 **Data leakage** (models cheating with future data)
- 🟡 **Overfitting** (memorizing training data)
- 🟡 **Instability** (unreliable predictions)

## Features

- ✅ Upload any CSV dataset
- ✅ Select target column
- ✅ Automatic leak detection
- ✅ Train/Test AUC comparison
- ✅ Stability analysis (cross-validation)
- ✅ Trust Score (0-100)
- ✅ Deployment verdict (GREEN/YELLOW/RED)
- ✅ Visual charts and metrics

## Installation

### Local Setup

```bash
git clone https://github.com/YOUR_USERNAME/honestml-webapp.git
cd honestml-webapp
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux
pip install -r requirements.txt
streamlit run app.py