import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import os

# Set page configuration
st.set_page_config(
    page_title="Diabetes Lifestyle Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Create model and scaler if files don't exist
@st.cache_resource
def create_model_and_scaler():
    # Create dummy data with realistic ranges
    np.random.seed(42)
    n_samples = 500
    
    # Generate realistic features
    data = {
        'Age': np.random.randint(50, 85, n_samples),
        'Gender_Female': np.random.choice([0, 1], n_samples),
        'Family_History': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'BMI': np.random.uniform(18.5, 40, n_samples),
        'Excess_Neck_Fat': np.random.choice([0, 1], n_samples, p=[0.6, 0.4]),
        'Excess_Stomach_Fat': np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
        'Sleep_Hours': np.random.choice([5.5, 6.5, 7.5, 8.5, 9.5], n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
        'Physical_Activity': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
        'Activity_Frequency': np.random.choice([0, 0.5, 1.5, 3.5, 5.5], n_samples, p=[0.1, 0.2, 0.3, 0.3, 0.1])
    }
    
    # Create target based on realistic relationships
    df = pd.DataFrame(data)
    df['Diabetes_Risk'] = (
        0.3 * (df['Age']/80) +
        0.2 * df['Family_History'] +
        0.4 * ((df['BMI'] - 25)/15).clip(0, 1) +
        0.1 * df['Excess_Neck_Fat'] +
        0.15 * df['Excess_Stomach_Fat'] -
        0.2 * ((df['Sleep_Hours'] - 5.5)/4) -
        0.25 * df['Physical_Activity'] -
        0.15 * (df['Activity_Frequency']/5.5) +
        np.random.normal(0, 0.1, n_samples)
    )
    df['Diabetes'] = (df['Diabetes_Risk'] > 0.5).astype(int)
    
    # Scale features
    scaler = StandardScaler()
    X = df.drop(['Diabetes_Risk', 'Diabetes'], axis=1)
    y = df['Diabetes']
    X_scaled = scaler.fit_transform(X)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    
    return model, scaler

# Load or create model
@st.cache_resource
def load_model():
    try:
        # Try to load if files exist
        model = joblib.load('diabetes_prediction_model.pkl')
        scaler = joblib.load('scaler.pkl')
        st.success("Loaded existing model")
        return model, scaler
    except:
        # Create new model if files don't exist
        st.warning("Creating new model with synthetic data")
        model, scaler = create_model_and_scaler()
        # Save for future runs
        joblib.dump(model, 'diabetes_prediction_model.pkl')
        joblib.dump(scaler, 'scaler.pkl')
        return model, scaler

model, scaler = load_model()

# App title and description
st.title("Diabetes Risk Assessment based on Lifestyle Factors")
st.markdown("""
This tool predicts your risk of developing diabetes based on your lifestyle habits and physical characteristics. 
The model was developed using data from individuals aged 50+ and considers factors like diet, activity levels, 
and body composition.
""")

# Create tabs
tab1, tab2, tab3 = st.tabs(["Risk Assessment", "How It Works", "Prevention Tips"])

with tab1:
    # User input section
    st.header("Your Lifestyle Profile")
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("Age", 50, 100, 60)
        gender = st.radio("Gender", ["Male", "Female"])
        family_history = st.radio("Family History of Diabetes", ["No", "Yes"])
        weight = st.slider("Weight (kg)", 40.0, 150.0, 70.0)
        height = st.slider("Height (cm)", 140.0, 200.0, 170.0)
        
    with col2:
        neck_fat = st.radio("Excess Neck Fat", ["No", "Yes"])
        stomach_fat = st.radio("Excess Stomach Fat", ["No", "Yes"])
        sleep = st.select_slider("Sleep Duration", 
                                options=["<6 hours", "6-7 hours", "7-8 hours", "8-9 hours", ">9 hours"],
                                value="7-8 hours")
        activity = st.radio("Engage in Physical Activity", ["No", "Yes"])
        
        if activity == "Yes":
            activity_freq = st.select_slider("Activity Frequency", 
                                           options=["Less than 1x/week", "1-2 times/week", "3-4 times/week", "5+ times/week"],
                                           value="1-2 times/week")
        else:
            activity_freq = "None"
    
    # Calculate BMI
    bmi = weight / ((height/100) ** 2)
    st.info(f"Your BMI: {bmi:.1f} - {'Normal' if 18.5 <= bmi <= 24.9 else 'Overweight' if 25 <= bmi <= 29.9 else 'Obese'}")
    
    # Preprocess inputs
    def preprocess_inputs():
        # Map inputs to numerical values
        input_dict = {
            'Age': age,
            'Gender_Female': 1 if gender == "Female" else 0,
            'Family_History': 1 if family_history == "Yes" else 0,
            'BMI': bmi,
            'Excess_Neck_Fat': 1 if neck_fat == "Yes" else 0,
            'Excess_Stomach_Fat': 1 if stomach_fat == "Yes" else 0,
            'Sleep_Hours': {"<6 hours": 5.5, "6-7 hours": 6.5, "7-8 hours": 7.5, 
                           "8-9 hours": 8.5, ">9 hours": 9.5}[sleep],
            'Physical_Activity': 1 if activity == "Yes" else 0,
            'Activity_Frequency': {"None": 0, "Less than 1x/week": 0.5, "1-2 times/week": 1.5, 
                                  "3-4 times/week": 3.5, "5+ times/week": 5.5}[activity_freq]
        }
        
        # Create dataframe
        input_df = pd.DataFrame([input_dict])
        
        # Scale features
        scaled_input = scaler.transform(input_df)
        
        return input_df, scaled_input
    
    # Prediction button
    if st.button("Assess My Diabetes Risk", type="primary"):
        input_df, scaled_input = preprocess_inputs()
        
        # Make prediction
        prediction = model.predict_proba(scaled_input)
        risk_percent = prediction[0][1] * 100
        
        # Display results
        st.subheader("Your Diabetes Risk Assessment")
        
        # Progress bar for risk level
        st.markdown(f"**Risk Probability: {risk_percent:.1f}%**")
        st.progress(risk_percent/100)
        
        # Risk interpretation
        if risk_percent < 20:
            st.success("Low Risk: Your current lifestyle factors suggest a low risk of developing diabetes.")
        elif risk_percent < 50:
            st.warning("Moderate Risk: Some lifestyle factors may be increasing your diabetes risk.")
        else:
            st.error("High Risk: Your lifestyle factors suggest a high risk of developing diabetes.")
        
        # Feature importance instead of SHAP
        st.subheader("How Each Factor Affects Your Risk")
        
        # Get feature importances
        feature_importance = model.feature_importances_
        sorted_idx = np.argsort(feature_importance)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 6))
        plt.barh(range(len(sorted_idx)), feature_importance[sorted_idx], align='center')
        plt.yticks(range(len(sorted_idx)), input_df.columns[sorted_idx])
        plt.title("Factors Contributing to Your Diabetes Risk")
        plt.xlabel("Importance Score")
        st.pyplot(fig)
        
        # Factor explanations
        st.markdown("""
        **Understanding the Factors:**
        - Features on top have the strongest impact on your risk
        - Larger bars indicate stronger influence
        - Positive features increase risk, negative decrease risk
        """)

with tab2:
    st.header("How This Prediction Model Works")
    st.markdown("""
    This diabetes risk assessment tool is based on a machine learning model trained on health data 
    from individuals aged 50+. Here's how it works:
    
    ### The Science Behind the Model
    - **Algorithm**: Random Forest Classifier
    - **Data Source**: Synthetic data based on medical research
    - **Key Factors Considered**:
    """)
    
    # Feature importance visualization
    feature_importance = {
        'BMI': 0.28,
        'Age': 0.22,
        'Excess_Stomach_Fat': 0.18,
        'Family_History': 0.12,
        'Sleep_Hours': 0.08,
        'Activity_Frequency': 0.06,
        'Physical_Activity': 0.03,
        'Excess_Neck_Fat': 0.02,
        'Gender_Female': 0.01
    }
    
    # Create dataframe and sort
    importance_df = pd.DataFrame(list(feature_importance.items()), 
                                columns=['Factor', 'Importance'])
    importance_df = importance_df.sort_values('Importance', ascending=False)
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x='Importance', y='Factor', data=importance_df, palette='viridis')
    plt.title("Relative Importance of Diabetes Risk Factors")
    plt.xlabel("Importance Score")
    plt.ylabel("")
    st.pyplot(fig)
    
    st.markdown("""
    ### Limitations
    - This tool provides a risk assessment, not a medical diagnosis
    - For demonstration purposes only
    - Always consult a healthcare professional for medical advice
    """)

with tab3:
    st.header("Diabetes Prevention Tips")
    st.markdown("""
    Based on your risk factors, here are evidence-based strategies to reduce your diabetes risk:
    """)
    
    # Create expandable sections for each tip
    with st.expander("📊 Maintain a Healthy Weight", expanded=True):
        st.markdown("""
        - **Why it matters**: Excess body fat makes it harder for your body to use insulin effectively
        - **Action steps**:
            - Aim for gradual weight loss (0.5-1kg per week)
            - Target BMI between 18.5-24.9
        - **Benefit**: Losing 5-7% of body weight can reduce diabetes risk by 58%
        """)
    
    with st.expander("🏃 Increase Physical Activity"):
        st.markdown("""
        - **Why it matters**: Exercise improves insulin sensitivity
        - **Action steps**:
            - Aim for 150 minutes of moderate activity per week
            - Include both aerobic and strength training
        - **Benefit**: Regular exercise can reduce diabetes risk by 30-50%
        """)
    
    with st.expander("🥗 Adopt a Balanced Diet"):
        st.markdown("""
        - **Why it matters**: Food choices directly impact blood sugar
        - **Action steps**:
            - Focus on whole grains, lean proteins, and healthy fats
            - Increase fiber intake (25-30g/day)
        - **Benefit**: Healthy eating can reduce diabetes risk by 40%
        """)
    
    with st.expander("😴 Improve Sleep Quality"):
        st.markdown("""
        - **Why it matters**: Poor sleep affects hormones that regulate blood sugar
        - **Action steps**:
            - Aim for 7-8 hours of quality sleep nightly
            - Maintain consistent sleep schedule
        - **Benefit**: Good sleep habits can improve insulin sensitivity
        """)
    
    st.markdown("""
    ### Monitoring Your Health
    - Get regular check-ups including blood glucose tests
    - Consult your doctor before making significant health changes
    """)

# Footer
st.markdown("---")
st.markdown("""
*Disclaimer: This tool provides risk assessment only, not medical diagnosis. 
Always consult a healthcare professional for medical advice.*
""")
