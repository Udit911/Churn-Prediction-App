# 🔮 Customer Churn Prediction System

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)

## 📌 Project Overview
Customer attrition (churn) is one of the biggest expenses for subscription-based businesses. This project is an end-to-end Machine Learning pipeline designed to predict whether a customer is at high risk of canceling their service. 

By identifying at-risk customers early, businesses can proactively offer targeted retention campaigns (like discounts or upgrades), saving millions in lost revenue.

**Live App / Demo:** https://churn-prediction-app-ytiximfhkinfbue8kd23n2.streamlit.app/

---

## 📊 The Data & Business Insights
The model was trained on the **Telco Customer Churn** dataset (7,000+ records). During Exploratory Data Analysis (EDA), several key drivers of churn were identified:
* **Contract Type:** Customers on "Month-to-Month" contracts are 4x more likely to churn compared to those on 1-year or 2-year contracts.
* **Tenure:** The highest risk of churn occurs within the first 12 months of the customer lifecycle.
* **Monthly Charges:** Higher monthly charges positively correlate with a higher churn probability.

---

## 🛠️ Technical Implementation & Challenges

### 1. Handling Class Imbalance (The "SMOTE" Solution)
In the dataset, roughly 75% of customers stayed and 25% churned. A standard model would naturally bias towards predicting "Stay", resulting in poor detection of actual churners. 
* **Solution:** I implemented **SMOTE (Synthetic Minority Over-sampling Technique)** on the training data to generate synthetic examples of the minority class. 
* **Result:** This significantly boosted the model's **Recall**, ensuring we catch a much higher percentage of at-risk customers.

### 2. Machine Learning Pipeline
* **Data Preprocessing:** Handled missing/empty values in continuous variables and applied **One-Hot Encoding** to categorical features.
* **Scaling:** Applied `StandardScaler` to normalize features like `Tenure` and `TotalCharges`.
* **Modeling:** Trained and evaluated multiple models (Logistic Regression, Decision Trees). The final chosen model is a **Random Forest Classifier** due to its superior performance in capturing complex, non-linear feature interactions.

---

## 🚀 How to Run the App Locally

If you want to test the Streamlit web application on your own machine, follow these steps:

**1. Clone the repository:**
```bash
git clone https://github.com/Udit911/Churn-Prediction-App.git
cd Churn-Prediction-App
