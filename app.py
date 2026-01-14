import streamlit as st
import joblib
import numpy as np
import pandas as pd
import altair as alt

# -------------------
# Load trained model
# -------------------
model = joblib.load("student_score_model.pkl")

# -------------------
# Page Config
# -------------------
st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="centered"
)

# -------------------
# Title
# -------------------
st.title("Student Score Prediction App 🎓")
st.markdown("Predict a student's score based on study habits and lifestyle factors.")

# -------------------
# Sidebar Inputs
# -------------------
st.sidebar.header("Input Features")

study_hours = st.sidebar.slider("Study Hours per Day", 0.0, 12.0, 2.0, 0.1)
online_hours = st.sidebar.slider("Online Study Hours per Day", 0.0, 12.0, 1.5, 0.1)
self_study = st.sidebar.slider("Self Study Hours per Day", 0.0, 12.0, 1.0, 0.1)
attendance = st.sidebar.slider("Attendance (%)", 0, 100, 60, 1)
sleep_hours = st.sidebar.slider("Sleep Hours per Day", 0.0, 12.0, 8.0, 0.1)

# -------------------
# Display Inputs
# -------------------
st.subheader("Student Input Values")

st.write({
    "Study Hours": study_hours,
    "Online Hours": online_hours,
    "Self Study": self_study,
    "Attendance": attendance,
    "Sleep Hours": sleep_hours
})

# -------------------
# Initialize Session State
# -------------------
if "pred_history" not in st.session_state:
    st.session_state.pred_history = []

# -------------------
# Predict Button
# -------------------
if st.button("Predict Score"):
    input_array = np.array([[study_hours, online_hours, self_study, attendance, sleep_hours]])
    prediction = model.predict(input_array)[0]

    st.success(f"Predicted Score: {prediction:.2f}")

    # Save prediction history
    st.session_state.pred_history.append({
        "Study Hours": study_hours,
        "Online Hours": online_hours,
        "Self Study": self_study,
        "Attendance": attendance,
        "Sleep Hours": sleep_hours,
        "Predicted Score": round(prediction, 2)
    })

# -------------------
# Show Prediction History Table + Chart
# -------------------
if st.session_state.pred_history:
    st.subheader("Prediction History")
    st.table(st.session_state.pred_history)

    # Convert to DataFrame
    df_history = pd.DataFrame(st.session_state.pred_history)
    df_history.reset_index(inplace=True)

    st.subheader("Predicted Score Chart")

    chart = alt.Chart(df_history).mark_line(point=True).encode(
        x=alt.X("index", title="Prediction Number"),
        y=alt.Y("Predicted Score", title="Score", scale=alt.Scale(domain=[0,100])),
        tooltip=["Study Hours","Online Hours","Self Study","Attendance","Sleep Hours","Predicted Score"]
    ).interactive()

    st.altair_chart(chart, use_container_width=True)

# -------------------
# Footer
# -------------------
st.markdown("---")
st.markdown("Developed by Abilasha 💻")
