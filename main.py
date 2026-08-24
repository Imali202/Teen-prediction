import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sklearn # Ensure sklearn is imported for version compatibility

# --- 1. Load the preprocessor and model ---
# IMPORTANT: Ensure 'preprocessing_pipeline_v1.pkl' and 'addiction_risk_classifier_v1.pkl'
# are in the same directory as this Streamlit app file.
try:
    preprocessor = joblib.load('preprocessing_pipeline_v1.pkl')
    model = joblib.load('addiction_risk_classifier_v1.pkl')
    # The classes were mapped as {'Low': 0, 'Moderate': 1, 'High': 2}
    # Check the actual classes from the loaded model if available, otherwise assume [0, 1, 2]
    # In the context, final_classifier.classes_ showed array([0, 1, 2])
    risk_tier_labels = {0: 'Low', 1: 'Moderate', 2: 'High'}
    st.success("Models and preprocessor loaded successfully!")
except FileNotFoundError:
    st.error("Error: Model or preprocessor files not found. ")
    st.error("Please ensure 'preprocessing_pipeline_v1.pkl' and 'addiction_risk_classifier_v1.pkl' ")
    st.error("are in the same directory as this Streamlit app.")
    st.stop() # Stop the app if files are not found

# --- 2. Feature Engineering Function (re-implemented from notebook) ---
def engineer_features(df_input: pd.DataFrame) -> pd.DataFrame:
    d = df_input.copy()
    d['sleep_deficit'] = 9 - d['Sleep_Hours']  # assumes ~9hr teen sleep guideline
    # Handle division by zero for 'Daily_Usage_Hours' column-wise
    daily_usage = d['Daily_Usage_Hours'].replace(0, np.nan)
    d['checks_per_hour'] = d['Phone_Checks_Per_Day'] / daily_usage
    d['social_to_total_ratio'] = d['Time_on_Social_Media'] / daily_usage
    d['edu_to_total_ratio'] = d['Time_on_Education'] / daily_usage

    d['checks_per_hour'] = d['checks_per_hour'].fillna(0)
    d['social_to_total_ratio'] = d['social_to_total_ratio'].fillna(0)
    d['edu_to_total_ratio'] = d['edu_to_total_ratio'].fillna(0)

    d['mental_health_composite'] = (d['Anxiety_Level'] + d['Depression_Level'] + (10 - d['Self_Esteem'])) / 3
    d['family_support_composite'] = (d['Family_Communication'] + d['Parental_Control'] * 10) / 2 # Assuming Parental_Control is 0 or 1
    d['bedtime_risk'] = d['Screen_Time_Before_Bed'] * d['sleep_deficit'].clip(lower=0)
    d['weekend_escalation'] = d['Weekend_Usage_Hours'] - d['Daily_Usage_Hours']
    return d

# --- Define the feature lists used during training for consistency ---
# These lists must match the columns expected by the preprocessor exactly
numeric_cols_final_app = ['Age', 'Daily_Usage_Hours', 'Sleep_Hours', 'Exercise_Hours', 'Screen_Time_Before_Bed', 'Phone_Checks_Per_Day', 'Apps_Used_Daily', 'Time_on_Social_Media', 'Time_on_Gaming', 'Time_on_Education', 'Weekend_Usage_Hours', 'Anxiety_Level', 'Depression_Level', 'Self_Esteem', 'Social_Interactions', 'Family_Communication', 'Academic_Performance', 'sleep_deficit', 'checks_per_hour', 'social_to_total_ratio', 'edu_to_total_ratio', 'mental_health_composite', 'family_support_composite', 'bedtime_risk', 'weekend_escalation']
categorical_cols_final_app = ['Gender', 'School_Grade', 'Phone_Usage_Purpose']
binary_cols_app = ['Parental_Control']

# --- 3. Streamlit App Layout ---
st.set_page_config(page_title="Teen Phone Addiction Risk Predictor", layout="wide")
st.title("📱 Teen Phone Addiction Risk Predictor")
st.markdown("Enter the details below to predict the phone addiction risk level for a teenager.")

st.header("Personal and Usage Information")

# Input fields organized in columns
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics & Core Habits")
    age = st.slider("Age", min_value=13, max_value=19, value=10)
    gender = st.selectbox("Gender", options=['Female', 'Male', 'Other'], index=1) # Default Male
    school_grade = st.selectbox("School Grade", options=['7th', '8th', '9th', '10th', '11th', '12th'], index=2) # Default 9th
    daily_usage_hours = st.number_input("Daily Usage Hours (hours)", min_value=0.0, max_value=12.0, value=5.0, step=0.1)
    sleep_hours = st.number_input("Sleep Hours", min_value=3.0, max_value=10.0, value=6.5, step=0.1)

with col2:
    st.subheader("Well-being & External Factors")
    academic_performance = st.slider("Academic Performance (0-100)", min_value=0, max_value=100, value=75)
    social_interactions = st.slider("Social Interactions (0-10)", min_value=0, max_value=10, value=5)
    exercise_hours = st.number_input("Exercise Hours", min_value=0.0, max_value=5.0, value=1.0, step=0.1) # Added this input
    anxiety_level = st.slider("Anxiety Level (0-10)", min_value=0, max_value=10, value=5)
    depression_level = st.slider("Depression Level (0-10)", min_value=0, max_value=10, value=5)
    self_esteem = st.slider("Self Esteem (0-10)", min_value=0, max_value=10, value=5)
    parental_control = st.radio("Parental Control Implemented?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

with col3:
    st.subheader("Phone Specifics")
    screen_time_before_bed = st.number_input("Screen Time Before Bed (hours)", min_value=0.0, max_value=3.0, value=1.0, step=0.1)
    phone_checks_per_day = st.number_input("Phone Checks Per Day", min_value=0, max_value=150, value=80)
    apps_used_daily = st.number_input("Apps Used Daily", min_value=0, max_value=20, value=12)
    time_on_social_media = st.number_input("Time on Social Media (hours)", min_value=0.0, max_value=5.0, value=2.5, step=0.1)
    time_on_gaming = st.number_input("Time on Gaming (hours)", min_value=0.0, max_value=4.0, value=1.5, step=0.1)
    time_on_education = st.number_input("Time on Education (hours)", min_value=0.0, max_value=3.0, value=1.0, step=0.1)
    phone_usage_purpose = st.selectbox("Primary Phone Usage Purpose", options=['Browsing', 'Social Media', 'Gaming', 'Education', 'Other'], index=0) # Default Browsing
    family_communication = st.slider("Family Communication (0-10)", min_value=0, max_value=10, value=5)
    weekend_usage_hours = st.number_input("Weekend Usage Hours (hours)", min_value=0.0, max_value=14.0, value=6.0, step=0.1)


# Create a DataFrame from inputs for feature engineering
input_data_raw = pd.DataFrame([{
    'Age': age,
    'Gender': gender,
    'School_Grade': school_grade,
    'Daily_Usage_Hours': daily_usage_hours,
    'Sleep_Hours': sleep_hours,
    'Academic_Performance': academic_performance,
    'Social_Interactions': social_interactions,
    'Exercise_Hours': exercise_hours, # Ensure this matches the feature list
    'Anxiety_Level': anxiety_level,
    'Depression_Level': depression_level,
    'Self_Esteem': self_esteem,
    'Parental_Control': parental_control,
    'Screen_Time_Before_Bed': screen_time_before_bed,
    'Phone_Checks_Per_Day': phone_checks_per_day,
    'Apps_Used_Daily': apps_used_daily,
    'Time_on_Social_Media': time_on_social_media,
    'Time_on_Gaming': time_on_gaming,
    'Time_on_Education': time_on_education,
    'Phone_Usage_Purpose': phone_usage_purpose,
    'Family_Communication': family_communication,
    'Weekend_Usage_Hours': weekend_usage_hours
}])

if st.button("Predict Addiction Risk"): # Button to trigger prediction
    # Apply feature engineering to the raw input data
    features_all_df = engineer_features(input_data_raw)

    # Select and order columns as expected by the preprocessor
    # The preprocessor uses names, so exact order within num/cat/binary groups doesn't strictly matter for ColumnTransformer,
    # but maintaining it is good practice.
    # The combination `numeric_cols_final_app + categorical_cols_final_app + binary_cols_app` represents all columns needed.
    X_predict_final = features_all_df[numeric_cols_final_app + categorical_cols_final_app + binary_cols_app]

    # Preprocess the input features
    X_predict_processed = preprocessor.transform(X_predict_final)

    # Make prediction
    prediction_encoded = model.predict(X_predict_processed)[0]

    # Decode prediction to human-readable label
    predicted_risk_tier = risk_tier_labels.get(prediction_encoded, "Unknown")

    st.subheader("Prediction Result:")
    if predicted_risk_tier == 'High':
        st.error(f"The predicted phone addiction risk level is: **{predicted_risk_tier}**")
        st.markdown("--- This teenager is predicted to have a **High** risk of phone addiction. Further intervention or support may be required. ---")
    elif predicted_risk_tier == 'Moderate':
        st.warning(f"The predicted phone addiction risk level is: **{predicted_risk_tier}**")
        st.markdown("--- This teenager is predicted to have a **Moderate** risk of phone addiction. Monitoring and guidance might be beneficial. ---")
    else:
        st.success(f"The predicted phone addiction risk level is: **{predicted_risk_tier}**")
        st.markdown("--- This teenager is predicted to have a **Low** risk of phone addiction. Continue to encourage healthy phone habits. ---")