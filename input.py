import streamlit as st
import pandas as pd
import numpy as np
from Predict import predict_diabetes

st.title("Detection if Patient have Diabities")
st.header("Provide Input Below")
Age = st.text_input("Enter your age")
BMI = st.text_input("Enter your Body Mass Index (BMI)")
Glucose = st.text_input("Enter your Glucose Level")
BloodPressure = st.text_input("Enter your Blood Pressure")
btn = st.button("Predict Diabetes")
data = np.array([[Age, BMI, Glucose, BloodPressure]])
if btn:
    result = predict_diabetes(data)
    label_map = {0: "There is no chance of diabetes", 1: "There is chance"}
    prediction = label_map[result[0]]
    st.info(prediction)
    # if result[0] == 1:
    #     st.error("The patient is likely to have Diabetes.")
    # else:
    #     st.success("The patient is unlikely to have Diabetes.")
