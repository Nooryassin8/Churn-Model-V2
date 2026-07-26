import streamlit as st
import pandas as pd
import pickle


# ---------------------------------------------------------
# Load the trained model and fitted encoder
# ---------------------------------------------------------

@st.cache_resource
def load_artifacts():
    """
    Load the final model and fitted encoder created
    in the model-training notebook.
    """

    with open("churn_model_healthy_meals.pkl", "rb") as f:
        model = pickle.load(f)

    with open("churn_encoder_healthy_meals.pkl", "rb") as f:
        encoder = pickle.load(f)

    return model, encoder


model, encoder = load_artifacts()


# ---------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------

# These numerical features must follow the same order
# used when the model was trained.
numeric_features = [
    "TOTAL_NUM_SESSIONS",
    "GROSS_TOTAL_SESSION_LENGTH",
    "ACTIVE_DAYS",
    "ACTIVE_QUARTERS",
    "AVG_SESSIONS_PER_ACTIVE_QUARTER",
    "AGE",
    "TECH_COMFORT_SCORE"
]

# These categorical features must follow the same order
# used when fitting the encoder.
categorical_features = [
    "INCOME_LEVEL",
    "EDUCATION",
    "DEVICE_TYPE"
]


# Read the exact category values from the fitted encoder.
# This prevents spelling, capitalization, or spacing differences.
category_options = {
    feature: [str(value) for value in values]
    for feature, values in zip(
        categorical_features,
        encoder.categories_
    )
}


# ---------------------------------------------------------
# Streamlit page
# ---------------------------------------------------------

st.set_page_config(
    page_title="Healthy Meals Churn Predictor",
    page_icon="🥗",
    layout="centered"
)

st.title("🥗 Healthy Meals Churn Predictor")

st.write(
    "Enter the customer's activity and demographic information "
    "to predict the likelihood of subscription renewal and churn."
)


# ---------------------------------------------------------
# User input form
# ---------------------------------------------------------

with st.form("customer_prediction_form"):

    st.subheader("Customer Activity")

    col1, col2 = st.columns(2)

    with col1:

        total_num_sessions = st.number_input(
            "Total Number of Sessions",
            min_value=0.0,
            value=40.0,
            step=1.0
        )

        active_days = st.number_input(
            "Active Days",
            min_value=0.0,
            value=10.0,
            step=1.0
        )

        avg_sessions_per_active_quarter = st.number_input(
            "Average Sessions per Active Quarter",
            min_value=0.0,
            value=10.0,
            step=0.5
        )

    with col2:

        gross_total_session_length = st.number_input(
            "Gross Total Session Length",
            min_value=0.0,
            value=1200.0,
            step=10.0
        )

        active_quarters = st.number_input(
            "Active Quarters",
            min_value=0,
            max_value=4,
            value=3,
            step=1
        )


    st.subheader("Customer Information")

    col3, col4 = st.columns(2)

    with col3:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=35,
            step=1
        )

        income_level = st.selectbox(
            "Income Level",
            options=category_options["INCOME_LEVEL"]
        )

        device_type = st.selectbox(
            "Device Type",
            options=category_options["DEVICE_TYPE"]
        )

    with col4:

        tech_comfort_score = st.number_input(
            "Tech Comfort Score",
            min_value=1,
            max_value=10,
            value=5,
            step=1
        )

        education = st.selectbox(
            "Education",
            options=category_options["EDUCATION"]
        )


    predict_button = st.form_submit_button(
        "Predict",
        type="primary",
        use_container_width=True
    )


# ---------------------------------------------------------
# Generate prediction
# ---------------------------------------------------------

if predict_button:

    # Build the categorical DataFrame.
    # Column names and order must match encoder training.
    categorical_df = pd.DataFrame(
        [{
            "INCOME_LEVEL": income_level,
            "EDUCATION": education,
            "DEVICE_TYPE": device_type
        }]
    )

    # Use transform only. Do not use fit_transform during deployment.
    encoded_values = encoder.transform(
        categorical_df[categorical_features]
    )

    encoded_df = pd.DataFrame(
        encoded_values,
        columns=encoder.get_feature_names_out(
            categorical_features
        )
    )

    # Build the numerical DataFrame using training column order.
    numeric_df = pd.DataFrame(
        [{
            "TOTAL_NUM_SESSIONS":
                total_num_sessions,

            "GROSS_TOTAL_SESSION_LENGTH":
                gross_total_session_length,

            "ACTIVE_DAYS":
                active_days,

            "ACTIVE_QUARTERS":
                active_quarters,

            "AVG_SESSIONS_PER_ACTIVE_QUARTER":
                avg_sessions_per_active_quarter,

            "AGE":
                age,

            "TECH_COMFORT_SCORE":
                tech_comfort_score
        }]
    )

    # Combine numerical features first, followed by encoded features.
    input_df = pd.concat(
        [
            numeric_df[numeric_features],
            encoded_df
        ],
        axis=1
    )

    # Match the exact training feature order stored by the model.
    if hasattr(model, "feature_names_in_"):
        input_df = input_df.reindex(
            columns=model.feature_names_in_,
            fill_value=0
        )

    # Generate probabilities.
    probabilities = model.predict_proba(input_df)[0]

    # Determine where classes 0 and 1 appear.
    class_positions = {
        class_label: index
        for index, class_label in enumerate(model.classes_)
    }

    renewal_probability = probabilities[
        class_positions[1]
    ]

    churn_probability = probabilities[
        class_positions[0]
    ]

    predicted_class = model.predict(input_df)[0]


    # -----------------------------------------------------
    # Assign churn-risk category
    # -----------------------------------------------------

    if churn_probability >= 0.60:
        risk = "High"

    elif churn_probability >= 0.40:
        risk = "Medium"

    else:
        risk = "Low"


    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    st.subheader("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            "Renewal Probability",
            f"{renewal_probability:.1%}"
        )

    with result_col2:
        st.metric(
            "Churn Probability",
            f"{churn_probability:.1%}"
        )


    if predicted_class == 1:
        st.success(
            "Predicted Outcome: Likely to Renew"
        )

    else:
        st.error(
            "Predicted Outcome: Likely to Churn"
        )


    if risk == "High":
        st.error(
            f"Churn Risk: {risk}"
        )

    elif risk == "Medium":
        st.warning(
            f"Churn Risk: {risk}"
        )

    else:
        st.success(
            f"Churn Risk: {risk}"
        )


    # Optional probability chart
    probability_data = pd.DataFrame(
        {
            "Outcome": [
                "Renewal",
                "Churn"
            ],
            "Probability": [
                renewal_probability,
                churn_probability
            ]
        }
    ).set_index("Outcome")

    st.subheader("Probability Comparison")

    st.bar_chart(probability_data)


    # Optional section for checking the model input
    with st.expander("View Prepared Model Input"):
        st.dataframe(
            input_df,
            use_container_width=True
        )