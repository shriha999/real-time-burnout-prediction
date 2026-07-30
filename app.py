import streamlit as st
import pickle
import numpy as np
import os

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(page_title="Burnout Predictor", layout="wide")

# ===============================
# LOAD MODEL & SCALER
# ===============================
if not os.path.exists("model.pkl") or not os.path.exists("scaler.pkl"):
    st.error("❌ model.pkl or scaler.pkl not found! Run training first.")
    st.stop()

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ===============================
# TITLE
# ===============================
st.markdown(
    "<h1 style='text-align:center; color:#FF4B4B;'>🔥 Burnout Risk Prediction System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>Enter your lifestyle details to predict burnout risk</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# ===============================
# INPUT SECTION
# ===============================
st.subheader("📝 Enter Your Details")

col1, col2, col3 = st.columns(3)

with col1:
    study = st.number_input("📚 Study Hours", 0.0, 15.0, 5.0)
    sleep = st.number_input("💤 Sleep Hours", 0.0, 12.0, 7.0)
    screen = st.number_input("📱 Screen Time (Hours)", 0.0, 15.0, 4.0)

with col2:
    stress = st.selectbox("😰 Stress Level", ["Low", "Medium", "High"])
    academic = st.selectbox("📊 Academic Pressure", ["Low", "Medium", "High"])
    gender = st.selectbox("👤 Gender", ["Female", "Male"])

with col3:
    physical = st.selectbox("🏃 Physical Activity", ["Yes", "No"])
    caffeine = st.selectbox("☕ Caffeine Intake", ["Yes", "No"])

# ===============================
# ENCODING
# ===============================
stress_map = {"Low": 2, "Medium": 5, "High": 9}
pressure_map = {"Low": 2, "Medium": 5, "High": 9}
yesno_map = {"Yes": 1, "No": 0}
gender_map = {"Female": 0, "Male": 1}

stress = stress_map[stress]
academic = pressure_map[academic]
physical = yesno_map[physical]
caffeine = yesno_map[caffeine]
gender = gender_map[gender]

st.markdown("---")

# ===============================
# PREDICTION BUTTON
# ===============================
if st.button("🔮 Predict Burnout Risk"):

    try:
        # Input order MUST match training
        input_data = np.array([[ 
            study,
            sleep,
            screen,
            stress,
            physical,
            academic,
            caffeine,
            gender
        ]])

        # Scale
        input_scaled = scaler.transform(input_data)

        # Predict
        prediction = model.predict(input_scaled)[0]

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_scaled)[0][1]
        else:
            probability = prediction

        risk = round(probability * 100, 2)

        # ===============================
        # RESULT DISPLAY
        # ===============================
        st.subheader("📊 Prediction Result")

        st.progress(int(risk))

        if risk > 75:
            st.markdown(f"<h2 style='color:red;'>🔥 {risk}% - High Risk</h2>", unsafe_allow_html=True)
        elif risk > 40:
            st.markdown(f"<h2 style='color:orange;'>⚠️ {risk}% - Moderate Risk</h2>", unsafe_allow_html=True)
        else:
            st.markdown(f"<h2 style='color:green;'>✅ {risk}% - Low Risk</h2>", unsafe_allow_html=True)

        # ===============================
        # RECOMMENDATIONS
        # ===============================
        st.subheader("💡 Recommendations")

        if risk > 75:
            st.error("High Burnout Risk! Take immediate action:")
            st.write("💤 Improve sleep")
            st.write("📵 Reduce screen time")
            st.write("🧘 Reduce stress levels")
            st.write("🏃 Do physical activity")
            st.write("👥 Talk to mentor/friends")

        elif risk > 40:
            st.warning("Moderate Burnout Risk:")
            st.write("💤 Sleep slightly more")
            st.write("📉 Manage academic pressure")
            st.write("🏃 Stay active")

        else:
            st.success("Low Burnout Risk:")
            st.write("😊 Maintain your routine")
            st.write("🏃 Stay active")
            st.write("🛌 Balanced lifestyle")

    except Exception as e:
        st.error(f"❌ Error: {e}")

# ===============================
# FOOTER
# ===============================
st.markdown("---")
st.markdown(
    "<p style='text-align:center;'>🎓 Burnout Prediction Mini Project</p>",
 
    unsafe_allow_html=True
)