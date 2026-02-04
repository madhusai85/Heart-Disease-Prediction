!pip install joblib
import streamlit as st
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import xgboost


model = joblib.load("heart_model.joblib")


st.title("Heart Disease Prediction with SHAP Explanations")


age = st.number_input("Age", min_value=0, max_value=120, value=30)
sex = st.selectbox("Sex", options=["Female", "Male"], index=1)  # 0: Female, 1: Male
cp = st.selectbox("Chest Pain Type", options=["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])
trtbps = st.number_input("Resting Blood Pressure (in mm Hg)", min_value=0, value=120)
chol = st.number_input("Cholesterol (in mg/dl)", min_value=0, value=200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=["No", "Yes"])  # 0: False, 1: True
restecg = st.selectbox("Resting Electrocardiographic Results", options=["Normal", "Abnormal", "Hypertrophy"])
thalachh = st.number_input("Maximum Heart Rate Achieved", min_value=0, value=150)
exng = st.selectbox("Exercise Induced Angina", options=["No", "Yes"])  # 0: No, 1: Yes
oldpeak = st.number_input("Oldpeak", min_value=0.0, value=1.0)
slp = st.selectbox("Slope of the Peak Exercise ST Segment", options=["Upsloping", "Flat", "Downsloping"])
caa = st.selectbox("Number of Major Vessels (0-3)", options=["0", "1", "2", "3"])
thall = st.selectbox("Thalassemia", options=["Normal", "Fixed Defect", "Reversible Defect"])  # 0-3 values


def map_input_to_numeric(sex, cp, fbs, restecg, exng, slp, caa, thall):
    sex_numeric = 1 if sex == "Male" else 0
    cp_numeric = ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"].index(cp)

    fbs_numeric = 1 if fbs == "Yes" else 0

    restecg_numeric = ["Normal", "Abnormal", "Hypertrophy"].index(restecg)

    exng_numeric = 1 if exng == "Yes" else 0

    slp_numeric = ["Upsloping", "Flat", "Downsloping"].index(slp)
    caa_numeric = int(caa)

    thall_numeric = ["Normal", "Fixed Defect", "Reversible Defect"].index(thall)

    return sex_numeric, cp_numeric, fbs_numeric, restecg_numeric, exng_numeric, slp_numeric, caa_numeric, thall_numeric

if st.button("Predict"):
   
    sex_numeric, cp_numeric, fbs_numeric, restecg_numeric, exng_numeric, slp_numeric, caa_numeric, thall_numeric = map_input_to_numeric(
        sex, cp, fbs, restecg, exng, slp, caa, thall
    )

 
    input_data = pd.DataFrame({
        'age': [age],
        'sex': [sex_numeric],
        'cp': [cp_numeric],
        'trtbps': [trtbps],
        'chol': [chol],
        'fbs': [fbs_numeric],
        'restecg': [restecg_numeric],
        'thalachh': [thalachh],
        'exng': [exng_numeric],
        'oldpeak': [oldpeak],
        'slp': [slp_numeric],
        'caa': [caa_numeric],
        'thall': [thall_numeric]
    })

   
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Heart Disease Detected!")
    else:
        st.success("No Heart Disease Detected.")
    
  
    explainer = shap.Explainer(model)
    shap_values = explainer(input_data)
    st.subheader("SHAP Waterfall Plot")
    shap_fig, ax = plt.subplots()
    shap.waterfall_plot(shap_values[0], max_display=12, show=False)
    st.pyplot(shap_fig)