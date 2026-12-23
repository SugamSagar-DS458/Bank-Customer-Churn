# 🌊 Churn Tide: Bank Customer Churn Prediction

**Who is about to leave the bank?** This project predicts which bank customers are likely to leave, shows what is linked to churn, and ranks who to call first.

It has two parts:

- **A notebook** that explores the data and compares six classical machine learning models with a neural network (ANN)
- **A Streamlit dashboard** that turns a Random Forest model into a tool for retention teams

## Features

| Tab | What you can do |
|---|---|
| **Score a customer** | Enter a customer's details, see their churn probability, and check how the score reacts to changes such as becoming an active member |
| **Why they leave** | Compare churn by age, country, number of products and activity, and see which inputs the model relies on |
| **Call list** | Rank current customers by risk, upload your own CSV, and download the result |
| **Model report** | View accuracy, recall, precision, ROC AUC, the confusion matrix, the ROC curve and a comparison of seven models |

A **call cut-off** slider in the sidebar sets the probability at which a customer is flagged.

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
cd <your-repo>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run Bank_Customer_Churn.py
```

Keep `Churn Modeling.csv` in the same folder as the app.

To run the notebook, also install Jupyter and TensorFlow:

```bash
pip install notebook tensorflow
jupyter notebook ANN_Assignment.ipynb
```

Before running it, change the path in the `pd.read_csv(...)` cell to `"Churn Modeling.csv"`.

## Project structure

```
├── ANN_Assignment.ipynb       # Exploration, model training and comparison
├── Bank_Customer_Churn.py     # Streamlit dashboard
├── Churn Modeling.csv         # Dataset
├── requirements.txt           # Python dependencies
└── README.md
```

## Results
### [MY LIVE MODEL](https://bank-customer-churn-sugamsagar-458.streamlit.app/)

### Dashboard model

A Random Forest trained on 8,000 customers and tested on 2,000 it never saw, at the default cut-off of 0.30:

| Metric | Score |
|---|---|
| Accuracy | 83.5% |
| Recall (leavers found) | 65.6% |
| Precision (flags that were right) | 58.3% |
| ROC AUC | 0.856 |

### Model comparison

Data is split first, then scaling and SMOTE are applied to the training rows only. Each model uses its default cut-off.

| Model | Accuracy | Precision | Recall | ROC AUC |
|---|---|---|---|---|
| Random Forest | 84.2% | 61.9% | 58.2% | 0.848 |
| SVC | 78.9% | 48.7% | 71.0% | 0.836 |
| Neural network (128-64, scikit-learn) | 78.3% | 47.7% | 67.3% | 0.818 |
| Naive Bayes | 74.4% | 42.3% | 72.0% | 0.816 |
| Logistic Regression | 70.8% | 38.4% | 72.0% | 0.773 |
| KNN | 73.1% | 40.0% | 65.1% | 0.763 |
| Decision Tree | 75.8% | 42.4% | 52.6% | 0.672 |

### A note on the notebook's scores

The notebook reports higher figures, such as about 90% accuracy for Random Forest and 86.5% for the Keras network. It applies SMOTE **before** the train/test split, so synthetic customers end up in the test set and the scores are optimistic. Use the tables above to judge performance on unseen customers.

## Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, TensorFlow/Keras, Matplotlib, Seaborn, Plotly and Streamlit

## Limitations

- "What would move the needle" shows how the model's score changes, not proof that an action will keep a customer.
- The model uses sensitive attributes such as gender, age and country. Check fairness and legal requirements before using it for real decisions.
