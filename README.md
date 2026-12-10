# Flood prediction - semi-supervised learning mini project

Files
- `flood_semi_supervised.ipynb` - full pipeline (EDA, preprocessing, semi-supervised experiments, comparison, best model)
- `app.py` - Streamlit app (single prediction with risk levels and explanation, CSV batch, semi-supervised comparison tab)
- `flood.csv` - put the real dataset here (copy of train.csv)

Semi-supervised methods compared: Self-Training (Logistic Regression, Random Forest, Gaussian Naive Bayes, k-NN as base classifier, thresholds 0.7/0.8/0.9), Label Spreading (k, alpha) and Label Propagation (k).

Run
1. `source venv/bin/activate` then `pip install -r requirements.txt`
2. Open the notebook, Kernel > Restart & Run All (about 6 min)
3. `streamlit run app.py`
