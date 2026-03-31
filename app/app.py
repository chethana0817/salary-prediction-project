import streamlit as st
import pickle
import numpy as np

# Load encoders
with open('../model/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

# Load model
with open('../model/salary_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Page config
st.set_page_config(
    page_title="Salary Prediction App",
    page_icon="💼",
    layout="wide"
)

# Title
st.title("💼 Professional Salary Prediction App")
st.markdown("Predict your expected salary based on company, role, and other factors.")

# Sidebar for inputs
st.sidebar.header("Input Parameters")

# Company Rating
rating = st.sidebar.slider(
    "Company Rating",
    min_value=1.0,
    max_value=5.0,
    value=3.0,
    step=0.1,
    help="Rate the company from 1 to 5 stars"
)

# Company Name
company_options = sorted(encoders['Company Name'].classes_)
company = st.sidebar.selectbox(
    "Company Name",
    company_options,
    help="Select the company you're interested in"
)

# Job Title
job_title_options = sorted(encoders['Job Title'].classes_)
job_title = st.sidebar.selectbox(
    "Job Title",
    job_title_options,
    help="Select your job title"
)

# Salaries Reported
reported = st.sidebar.number_input(
    "Number of Salaries Reported",
    min_value=1,
    max_value=1000,
    value=1,
    help="Number of similar salaries reported for this role"
)

# Location
location_options = sorted(encoders['Location'].classes_)
location = st.sidebar.selectbox(
    "Location",
    location_options,
    help="Select the job location"
)

# Employment Status
status_options = sorted(encoders['Employment Status'].classes_)
status = st.sidebar.selectbox(
    "Employment Status",
    status_options,
    help="Select employment type"
)

# Job Role
role_options = sorted(encoders['Job Roles'].classes_)
role = st.sidebar.selectbox(
    "Job Role",
    role_options,
    help="Select your job role category"
)

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Prediction Results")
    if st.button("🔮 Predict Salary", type="primary", use_container_width=True):
        # Encode inputs
        company_encoded = encoders['Company Name'].transform([company])[0]
        job_title_encoded = encoders['Job Title'].transform([job_title])[0]
        location_encoded = encoders['Location'].transform([location])[0]
        status_encoded = encoders['Employment Status'].transform([status])[0]
        role_encoded = encoders['Job Roles'].transform([role])[0]

        input_data = np.array([[rating, company_encoded, job_title_encoded, reported, location_encoded, status_encoded, role_encoded]])

        prediction = model.predict(input_data)

        st.success(f"🎯 Predicted Annual Salary: ₹ {prediction[0]:,.0f}")
        st.info("This is an estimate based on historical data. Actual salaries may vary.")

with col2:
    st.subheader("Summary")
    st.metric("Company Rating", f"{rating}/5")
    st.metric("Location", location)
    st.metric("Employment", status)
    st.metric("Job Role", role)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit | Data-driven salary insights")