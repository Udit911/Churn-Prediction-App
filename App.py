import streamlit as st
import pandas as pd
import numpy as np
import pickle

# 1. Load the saved artifacts
# We need the model, the scaler, and the exact column names it was trained on
with open('churn_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('model_columns.pkl', 'rb') as f:
    model_columns = pickle.load(f)

# 2. App Title and Description
st.title("🔮 Customer Churn Predictor")
st.write("Enter customer details to see if they are likely to cancel their subscription.")

# 3. Create Input Fields for the User
# We will focus on the most important features we found in EDA
col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 50.0)
    total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 500.0)

with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])

# 4. The "Predict" Button Logic
if st.button("Predict Churn Risk"):
    
    # A. Create a dataframe from the inputs
    input_data = pd.DataFrame({
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'Contract': [contract],
        'InternetService': [internet_service],
        'PaymentMethod': [payment_method]
        # Add other columns here if your model used them, initialized to default values
    })

    # B. Preprocessing (The tricky part!)
    # We must treat this single row exactly like we treated the training data
    
    # 1. One-Hot Encoding
    input_data = pd.get_dummies(input_data)
    
    # 2. Align with Training Columns (Crucial!)
    # If the user selected 'DSL', the 'Fiber optic' column won't exist in this single row.
    # We reindex to ensure we have all columns the model expects, filling missing ones with 0.
    input_data = input_data.reindex(columns=model_columns, fill_value=0)
    
    # 3. Scale the numerical columns
    # Note: We use .transform(), NOT .fit_transform()
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    input_data[numerical_cols] = scaler.transform(input_data[numerical_cols])

    # C. Make the Prediction
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1] # Probability of Churn (Class 1)

    # D. Display Result
    st.markdown("---")
    if prediction[0] == 1:
        st.error(f"⚠️ High Risk! This customer is likely to churn.\n\nProbability: {probability:.2%}")
    else:
        st.success(f"✅ Safe. This customer is likely to stay.\n\nProbability: {probability:.2%}")