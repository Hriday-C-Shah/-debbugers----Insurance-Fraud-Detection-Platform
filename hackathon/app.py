import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from groq import Groq

# -------------------------------
# Groq API
# -------------------------------
GROQ_API_KEY = "your_groq_api_key_here"
client = Groq(api_key=GROQ_API_KEY)

# -------------------------------
# Generate Dummy Dataset
# -------------------------------
np.random.seed(42)

data = pd.DataFrame({
    "claim_amount": np.random.randint(1000, 50000, 200),
    "customer_age": np.random.randint(18, 80, 200),
    "previous_claims": np.random.randint(0, 10, 200),
    "policy_duration": np.random.randint(1, 15, 200),
    "fraud": np.random.randint(0,2,200)
})

X = data.drop("fraud", axis=1)
y = data["fraud"]

# -------------------------------
# Train Model
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train,y_train)

pred = model.predict(X_test)
accuracy = accuracy_score(y_test,pred)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🚨 Insurance Fraud Detection System")

st.write("AI system to detect suspicious insurance claims.")

st.sidebar.header("Enter Claim Details")

claim_amount = st.sidebar.number_input("Claim Amount",1000,100000)
customer_age = st.sidebar.number_input("Customer Age",18,100)
previous_claims = st.sidebar.number_input("Previous Claims",0,20)
policy_duration = st.sidebar.number_input("Policy Duration (Years)",1,30)

# Prediction
input_data = np.array([[claim_amount,customer_age,previous_claims,policy_duration]])
prediction = model.predict(input_data)[0]
risk_score = model.predict_proba(input_data)[0][1]

# -------------------------------
# Show Results
# -------------------------------
if st.button("Analyze Claim"):

    if prediction == 1:
        st.error("⚠️ Fraudulent Claim Detected")
    else:
        st.success("✅ Claim Looks Legitimate")

    st.write("### Risk Score")
    st.progress(float(risk_score))

    st.write("Model Accuracy:",accuracy)

    # -------------------------------
    # Groq Explanation
    # -------------------------------

    prompt = f"""
    Analyze this insurance claim and explain if it may be fraudulent.

    Claim Amount: {claim_amount}
    Customer Age: {customer_age}
    Previous Claims: {previous_claims}
    Policy Duration: {policy_duration}
    Risk Score: {risk_score}

    Explain the fraud risk.
    """

    response = client.chat.completions.create(
        model="llama3-70b-8192",
        messages=[{"role":"user","content":prompt}]
    )

    explanation = response.choices[0].message.content

    st.write("### AI Investigation Explanation")
    st.write(explanation)
