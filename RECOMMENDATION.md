# Evaluation Strategy Comparison Report

## Dataset Summary
- **Dataset**: Breast Cancer Wisconsin (Diagnostic)
- **Size**: 569 samples × 30 features
- **Task**: Binary Classification (Malignant vs Benign)
- **Challenge**: Moderate class imbalance (37% malignant, 63% benign)
- **Metric Used**: ROC-AUC

## Comparison Summary
Both evaluation strategies demonstrated exceptional performance after feature scaling, with near perfect ROC-AUC scores across all folds. The stratified approach (Partner B) showed lower variance (CV Std: 0.0048) compared to the random holdout approach (Partner A: CV Std: 0.0063), representing a 23.8% reduction in variance. Notably, the stratified strategy achieved a higher mean CV score (0.9957 vs 0.9946), though Partner A had a marginally higher test score (0.9974 vs 0.9954). Partner A achieved a perfect 1.0000 score in one fold, illustrating how random splits can create easier test cases by chance. The consistently high scores across all folds (>0.98) demonstrate that feature scaling significantly improved convergence and model performance for both strategies, while the lower variance in stratified folds confirms its superior statistical reliability.

## Split Strategy Rationale
The stratified splitting approach is more appropriate for the Breast Cancer Wisconsin dataset because it maintains the natural 37:63 malignant to benign class ratio in each fold. Medical datasets commonly exhibit imbalanced distributions where benign cases outnumber malignant ones, reflecting real-world clinical scenarios. Random splitting risks creating folds with disproportionate class distributions, potentially leading to biased performance estimates—especially problematic when the minority class (malignant tumors) carries higher clinical significance. Stratified sampling ensures each training fold sees representative examples of both classes, making the model's learned decision boundary more reliable and the performance estimates more trustworthy.

## Data Leakage Analysis
A critical leakage risk in this dataset involves the improper splitting of samples from the same patient across training and test sets. If multiple measurements from one patient appear in both sets, the model could exploit patient-specific patterns rather than generalizable tumor characteristics, artificially inflating performance metrics. Our stratified split with a fixed random seed (42) mitigates this by ensuring a clean separation between training and test data while preserving class balance. Additionally, by performing cross validation only on the training set and never touching the test set until final evaluation, we prevent information leakage from test data influencing model selection or hyperparameter choices.

## Final Recommendation
We recommend the **stratified cross-validation strategy (Partner B)** for production deployment of breast cancer classification models. Despite Partner A achieving a slightly higher test score (0.9974 vs 0.9954), the 23.8% lower variance in Partner B's CV scores (0.0048 vs 0.0063) indicates more stable and predictable performance crucial in medical applications where consistent reliability matters more than marginal accuracy gains. Partner B also achieved a higher mean CV score (0.9957 vs 0.9946), demonstrating better average performance across diverse data splits. The stratified approach provides better protection against class distribution shifts between training and deployment, ensuring the model performs reliably even if future patient populations differ slightly from the training data. Partner A's perfect 1.0000 score in one fold highlights how random sampling can create artificially easy test cases, whereas stratified sampling provides more realistic performance estimates. The computational overhead is negligible (both strategies run in under 5 seconds), making the improved statistical properties well worth the minimal added complexity. The addition of StandardScaler preprocessing eliminated convergence warnings and improved performance for both strategies, demonstrating the importance of feature scaling for logistic regression on datasets with varying feature magnitudes.

## Reproducibility Instructions

### Environment Setup
```bash
pip install scikit-learn==1.3.2 pandas==2.1.4 numpy==1.26.2
```

### Running Evaluations
```bash
# Partner A - Random Holdout + Standard KFold
python eval_partner_a.py

# Partner B - Stratified Split + StratifiedKFold
python eval_partner_b.py
```

### Expected Runtime
- Partner A: ~2-3 seconds
- Partner B: ~2-3 seconds

### Random Seeds
All scripts use `random_state=42` for reproducibility. Both partners use `max_iter=1000` for logistic regression with StandardScaler preprocessing to ensure convergence.