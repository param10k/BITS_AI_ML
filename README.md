# ML Assignment 2 — QSAR Biodegradation Classification

**BITS Pilani | Machine Learning | Assignment 2**

End-to-end binary classification project: train and compare five ML models on chemical biodegradability data, evaluate with six metrics, and deploy an interactive Streamlit app.

---

## a. Problem statement

The goal is to predict whether a chemical compound is **readily biodegradable** in the environment using **QSAR (Quantitative Structure–Activity Relationship) molecular descriptors**. This supports environmental risk assessment by identifying chemicals that may persist in ecosystems versus those that degrade more easily. The problem is formulated as **binary classification**: not readily biodegradable (NRB) vs. readily biodegradable (RB).

---

## b. Dataset description

| Property           | Value                                                                                      |
| ------------------ | ------------------------------------------------------------------------------------------ |
| **Source**         | [UCI QSAR Biodegradation](https://archive.ics.uci.edu/dataset/254/qsar+biodegradation)     |
| **Instances**      | 1,055                                                                                      |
| **Features**       | 41 numeric molecular descriptors (`Feature_1` … `Feature_41`)                              |
| **Target**         | `Class` — binary classification                                                            |
| **Missing values** | None                                                                                       |
| **Train/Test split** | 80/20 stratified split (`random_state=42`)                                               |
| **Test file**      | `test_data.csv` (211 rows)                                                                 |

### Class labels (verified from UCI)

| Class value | UCI label | Meaning                     | Count (full dataset) |
| ----------- | --------- | --------------------------- | -------------------- |
| 0           | NRB       | Not readily biodegradable   | 699 (66.3%)          |
| 1           | RB        | Readily biodegradable       | 356 (33.7%)          |

### Preprocessing

- Downloaded `biodeg.csv` from UCI (semicolon-separated).
- Mapped `NRB` → 0 and `RB` → 1 for modeling.
- Applied `StandardScaler` in pipelines for Logistic Regression and kNN.
- Binary AUC computed on the positive class RB (`Class = 1`).

---

## c. GitHub repository link

**Repository:** `https://github.com/<your-username>/ml-assignment-2-qsar-biodegradation`


---

## d. Models used

Five classifiers were trained on the same training set and evaluated on the held-out test set:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbor (kNN)
4. Naive Bayes (Gaussian)
5. Random Forest (Ensemble)

### Comparison table (test set metrics)

| ML Model Name                    | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
| -------------------------------- | -------- | ------ | --------- | ------ | ------ | ------ |
| Logistic Regression              | 0.8626   | 0.9136 | 0.8000    | 0.7887 | 0.7943 | 0.6912 |
| Decision Tree                    | 0.8152   | 0.7844 | 0.7424    | 0.6901 | 0.7153 | 0.5796 |
| kNN                              | 0.8531   | 0.8973 | 0.7703    | 0.8028 | 0.7862 | 0.6747 |
| Naive Bayes                      | 0.6967   | 0.8650 | 0.5276    | 0.9437 | 0.6768 | 0.4972 |
| Random Forest (Ensemble)         | 0.8768   | 0.9446 | 0.8947    | 0.7183 | 0.7969 | 0.7188 |

### Observations on model performance

| ML Model Name                    | Observation about model performance                                                                                                                                                      |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Logistic Regression              | Strong baseline with high AUC (0.91). Performs well on linearly separable molecular patterns and gives balanced precision and recall on the minority RB class.                           |
| Decision Tree                    | Lowest AUC (0.78) among the five models. Tends to overfit on descriptor interactions; acceptable accuracy but weaker probability ranking for ranking compounds.                          |
| kNN                              | Good recall on the RB class (0.80) after feature scaling. Performance depends on local similarity of molecular descriptors; inference cost grows with upload size.                       |
| Naive Bayes                      | Highest recall (0.94) but lowest precision (0.53), so it flags many compounds as biodegradable. The feature-independence assumption is unrealistic for correlated molecular descriptors. |
| Random Forest (Ensemble)         | Best accuracy (0.88) and AUC (0.94). Handles non-linear descriptor relationships and class imbalance better than a single tree; strongest precision on RB.                               |
| Overall Winner for your dataset? | **Random Forest (Ensemble)** is the overall winner for this imbalanced QSAR biodegradation task, where **AUC, MCC, F1, and Precision** matter most to rank compounds reliably            |
|                                  | and avoid false "readily biodegradable" calls in environmental screening; Random Forest performs best on these,                                                                          |
|                                  | while **kNN** is the best alternative when higher recall on the RB class is more important than precision.                                                                               |

---

## Project structure

```
Assignment2/
├── app.py
├── config.py
├── train_models.py
├── requirements.txt
├── README.md
├── test_data.csv
├── model_metrics.csv
└── model/
    ├── logistic_regression.joblib
    ├── decision_tree.joblib
    ├── knn.joblib
    ├── naive_bayes.joblib
    ├── random_forest.joblib
    └── feature_columns.joblib
```


## Streamlit deployment

**Live app:** `https://<your-app>.streamlit.app`


---

## Author

Param Puranik — Machine Learning (Assignment 2)
