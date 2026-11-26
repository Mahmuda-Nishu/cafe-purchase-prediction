# Café Meal Purchase Prediction

**Predicting which café transactions include a meal: comparing tree-based models, and why accuracy alone is misleading**

## Business question
Given the items and total of a café transaction, did the customer buy a **meal**? Predicting meal demand helps a café plan food preparation, staffing and promotions.

## Data
- **14,169 transactions** from a café's point-of-sale system (January to May 2019), course-provided
- 80 features: transaction total, discounts, and the quantity of each item (coffee sizes, sodas, snacks, pastries…)
- Target: `meal` (1 = bought a meal). Only **17.7%** of transactions include a meal, so the classes are imbalanced.

## Method
1. **Time-based validation:** trained on older transactions and tested on the newest 20% (April 10 to May 2), just like predicting next month from past data. A random split would mix future and past transactions.
2. **Baseline:** a "model" that always predicts *no meal*, to show what accuracy means here.
3. Compared **Decision Tree, Random Forest and XGBoost** with accuracy, precision, recall, F1 and ROC AUC.
4. Retrained the best model (highest F1) on all data, predicted the 1,000 test transactions, and examined feature importance.

## Results (validation set)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Baseline (always "no meal") | 82.6% | – | 0% | – | 0.50 |
| Decision Tree | 87.4% | 77.4% | 39.0% | 0.52 | 0.86 |
| **Random Forest** | **89.1%** | 71.2% | **62.4%** | **0.67** | **0.89** |
| XGBoost | 88.1% | 73.0% | 50.0% | 0.59 | 0.89 |

**Key insights:**
- **Accuracy is misleading here.** Predicting "no meal" every time already scores 82.6% but catches zero meals. That's why the models are compared on **recall and F1**, which measure how many real meal purchases they find.
- **Random Forest is the best model:** it finds **62% of meal purchases** (vs. 50% for XGBoost) while keeping precision above 70%.
- **The transaction total is by far the strongest signal**, since meals cost more than drinks or snacks. Individual drinks and snacks add a little extra information.

![Feature importance](feature_importance.png)

## Files
- `predict.py`: compares the models, trains the final model and saves the results
- `modelFit.pkl`: trained Random Forest · `predictions.csv`: predictions for the test transactions
- `assignment2.ipynb`: original notebook

## Tools
Python · pandas · scikit-learn · XGBoost · Matplotlib

## How to run
```bash
pip install -r requirements.txt
python predict.py
```

---
*Original model built for ECON 8310 Business Forecasting, University of Nebraska Omaha; extended in 2026 with time-based validation, a baseline, and multi-metric model comparison.*
