# 🌊 Churn Tide: Bank Customer Churn Prediction

**Who is about to leave the bank?** This project predicts which bank customers are likely to leave, shows what is linked to churn, and ranks who to call first.

It has two parts:

- **A notebook** that explores the data, treats outliers, compares six classical machine learning models with a neural network (ANN), and tunes the network with KerasTuner
- **A Streamlit dashboard** that scores customers with a Random Forest or the tuned neural network, for retention teams

## Features

| Tab | What you can do |
|---|---|
| **Score a customer** | Try a sample customer or enter your own, see the churn probability, and check how the score reacts to changes such as becoming an active member |
| **Explore the data** | View the target balance, correlations, outliers before and after capping, distributions and skew |
| **Why they leave** | Compare churn by age, country, number of products and activity, zoom into the churn wheel, and see which inputs the Random Forest relies on |
| **Call list** | Rank current customers by risk, upload your own CSV, and download the result |
| **Model report** | View accuracy, recall, precision, ROC AUC, the confusion matrix, the ROC curve and a comparison of eight models |

In the sidebar, **Score with** switches between the Random Forest (default) and the tuned neural network, and **call cut-off** sets the probability at which a customer is flagged.

## How the dashboard prepares data

1. Split into 8,000 training and 2,000 test customers, stratified by `Exited`.
2. Cap outliers with the 1.5 × IQR rule, using limits learned from the training rows. This covers `CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts` and `EstimatedSalary`.
3. Encode `Geography` and `Gender` as numbers.
4. Scale the inputs where the model needs it.

SMOTE is used only in the model comparison, on training rows. The two scoring models are trained without it.

The tuned network uses the best settings from the notebook's KerasTuner search: two hidden layers (128 and 32, ReLU), dropout 0.2, the Adam optimiser with a learning rate of about 0.002, and mean squared error loss. The dashboard does not repeat the search.

## Dataset

`Churn Modeling.csv` holds 10,000 customers from France, Germany and Spain. About 20.4% of them left the bank.

| Column | Description |
|---|---|
| `CreditScore` | Customer's credit score |
| `Geography` | Country: France, Germany or Spain |
| `Gender` | Female or Male |
| `Age` | Age in years |
| `Tenure` | Years with the bank |
| `Balance` | Account balance |
| `NumOfProducts` | Number of bank products held |
| `HasCrCard` | Has a credit card (1 = yes) |
| `IsActiveMember` | Is an active member (1 = yes) |
| `EstimatedSalary` | Estimated salary |
| `Exited` | **Target:** left the bank (1 = yes) |

`RowNumber`, `CustomerId` and `Surname` are identifiers and are not used for training.

## Getting started

```bash
git clone https://github.com/<SugamSagar-DS458>/<Bank-Customer-Churn>.git
cd <Bank-Customer-Churn>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run Bank_Customer_Churn.py
```

Keep `Churn Modeling.csv` and the `fonts` folder in the same folder as the app.

The Random Forest trains on first launch. Choosing the tuned neural network, or turning on **Compare all models**, takes a few minutes the first time.

To run the notebook, also install Jupyter:

```bash
pip install notebook
jupyter notebook ANN_Assignment.ipynb
```

Before running it, change the path in the `pd.read_csv(...)` cell to `"Churn Modeling.csv"`.

## Project structure

```
├── config.toml                # Dashboard colour theme
├── fonts/                     # Bundled fonts and their licences
├── ANN_Assignment.ipynb       # Exploration, training, tuning and comparison
├── Bank_Customer_Churn.py     # Streamlit dashboard
├── Churn Modeling.csv         # Dataset
├── requirements.txt           # Python dependencies
└── README.md
```

## Results
### [My Live Model](https://bank-customer-churn-sugamsagar-458.streamlit.app/)

### Dashboard models

Trained on 8,000 customers and tested on 2,000 they never saw, at the default cut-off of 0.30:

| Metric | Random Forest | Tuned neural network |
|---|---|---|
| Accuracy | 83.9% | 83.4% |
| Recall (leavers found) | 65.8% | 63.1% |
| Precision (flags that were right) | 59.3% | 58.4% |
| ROC AUC | 0.855 | 0.850 |

### Model comparison

Data is split first. Outlier limits, scaling and SMOTE come from the training rows only. Each model uses a 0.5 cut-off.

| Model | Accuracy | Precision | Recall | ROC AUC |
|---|---|---|---|---|
| Random Forest | 83.8% | 60.8% | 56.8% | 0.841 |
| Tuned neural network | 77.9% | 47.1% | 70.8% | 0.835 |
| SVC | 78.8% | 48.5% | 71.0% | 0.833 |
| Naive Bayes | 73.5% | 41.3% | 72.7% | 0.813 |
| Neural network (128-64) | 80.5% | 51.9% | 57.3% | 0.789 |
| Logistic Regression | 70.9% | 38.4% | 71.7% | 0.778 |
| KNN | 73.3% | 40.4% | 65.6% | 0.765 |
| Decision Tree | 76.2% | 42.9% | 52.3% | 0.673 |

Neural network results can differ slightly between machines.

### A note on the notebook's scores

The notebook reports higher figures: about 90.5% accuracy for Random Forest, 86.0% for the baseline Keras network, and 82.6% accuracy with 0.902 ROC AUC for the tuned network. It applies SMOTE **before** the train/test split, so synthetic customers end up in the test set and the scores are optimistic. Use the tables above to judge performance on unseen customers.

## Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, TensorFlow/Keras, KerasTuner, Matplotlib, Seaborn, Plotly and Streamlit

## Limitations

- "What would move the needle" shows how the model's score changes, not proof that an action will keep a customer.
- The model uses sensitive attributes such as gender, age and country. Check fairness and legal requirements before using it for real decisions.
