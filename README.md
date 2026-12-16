# Loan Default Risk Predictor

Predicts the risk that a borrower will be seriously delinquent within 2 years.
Trained on the "Give Me Some Credit" dataset (150k records, 6.7% defaults).

## Live demo
https://loan-default-predictor-5x3yz.streamlit.app/

## Approach
- Handled severe class imbalance: compared no resampling, SMOTE and class weights
- Benchmarked 5 models: Logistic Regression, Random Forest (3 variants), Gradient Boosting
- Tuned the decision threshold to minimise an assumed cost (missed default = 5x a false alarm)

## Results (20% held-out test set)
| Model | Recall | Precision | ROC-AUC |
|---|---|---|---|
| LogReg baseline | 0.045 | 0.581 | 0.714 |
| RF no resampling | 0.171 | 0.605 | 0.868 |
| RF + SMOTE | 0.659 | 0.231 | 0.841 |
| RF + class weights | 0.738 | 0.234 | 0.866 |
| GradBoost + class weights | 0.770 | 0.222 | 0.869 |

Tuned threshold of 0.75 cut assumed error cost by 18% vs the default 0.5.
The 5:1 cost ratio is an assumption, not real lender data.

## Run locally
1. Download cs-training.csv from Kaggle (Give Me Some Credit)
2. `python -m pip install -r requirements.txt`
3. `python train.py`
4. `python -m streamlit run app.py`

## Limitations
Scores come from a class-weighted model, so they are relative risk, not true probabilities.