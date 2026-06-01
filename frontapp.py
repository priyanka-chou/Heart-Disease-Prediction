import streamlit as st
import pandas as pd
import joblib

model=joblib.load('KNN_heart.pkl')
scaler=joblib.load('scaler_heart.pkl')
columns=joblib.load('columns_heart.pkl')

st.title("Heart Disease Prediction App ❤️")
st.markdown("Provide the following details")

age=st.slider("Age",18,100,40)
sex=st.selectbox("Sex",["Male","Female"])
cp=st.selectbox("Chest Pain Type",["Typical Angina","Atypical Angina","Non-Anginal Pain","Asymptomatic"])
trestbps=st.slider("Resting Blood Pressure",80,200,120)
chol=st.slider("Cholesterol",100,400,200)
fbs=st.selectbox("Fasting Blood Sugar",["Yes","No"])
restecg=st.selectbox("Resting Electrocardiographic Results",["Normal","ST-T Wave Abnormality","Left Ventricular Hypertrophy"])
thalach=st.slider("Maximum Heart Rate Achieved",60,200,150)
exang=st.selectbox("Exercise Induced Angina",["Yes","No"])
oldpeak=st.slider("ST Depression Induced by Exercise",0.0,6.0,1.0)
slope=st.selectbox("Slope of the Peak Exercise ST Segment",["Upsloping","Flat","Downsloping"])
ca=st.slider("Number of Major Vessels Colored by Fluoroscopy",0,3,1)
thal=st.selectbox("Thalassemia",["Normal","Fixed Defect","Reversible Defect"])

if st.button("Predict"):
    raw_data = {
        'Age': age,
        'Sex': sex,
        'Chest Pain Type': cp,
        'Resting Blood Pressure': trestbps,
        'Cholesterol': chol,
        'Fasting Blood Sugar': fbs,
        'Resting Electrocardiographic Results': restecg,
        'Maximum Heart Rate Achieved': thalach,
        'Exercise Induced Angina': exang,
        'ST Depression Induced by Exercise': oldpeak,
        'Slope of the Peak Exercise ST Segment': slope,
        'Number of Major Vessels Colored by Fluoroscopy': ca,
    }

    df = pd.DataFrame([raw_data])

    for col in columns:
        if col not in df.columns:
            df[col] = 0

    df = df[columns]

    df_scaled = scaler.transform(df)
    prediction = model.predict(df_scaled)

    if prediction[0] == 1:
        st.error("The person is likely to have heart disease.")
    else:
        st.success("The person is unlikely to have heart disease.")