import streamlit as st
import pandas as pd

from prediction_engine import (
    load_model,
    predict_osteoporosis
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(

    page_title="Osteoporosis Classification",

    page_icon="🦴",

    layout="wide"
)

st.title("Osteoporosis Classification System")

st.caption(
    "Machine Learning Research Project | First Quadrant Labs"
)

st.warning(

    "Research and educational demonstration only. "
    "This application is not a clinical diagnostic system "
    "and does not estimate future osteoporosis risk."
)


# ============================================================
# MODEL SELECTION
# ============================================================

model_options = {

    "Primary - Age-only Decision Tree":
        "Primary_Model",

    "Age-only Random Forest":
        "Age_Only_Comparison",

    "Multivariable Decision Tree":
        "Multivariable_Alternative",

    "Full-feature Decision Tree":
        "Full_Feature_Reference",

    "Recall-oriented Random Forest":
        "Recall_Oriented_Alternative"
}

st.sidebar.header("Model Configuration")

selected_label = st.sidebar.selectbox(

    "Select Research Model",

    list(model_options.keys())
)

selected_role = model_options[selected_label]


@st.cache_resource
def get_model(role):

    return load_model(role)


bundle = get_model(selected_role)

st.sidebar.write(
    "**Algorithm:**", bundle["model"]
)

st.sidebar.write(
    "**Number of Predictors:**",
    bundle["number_of_features"]
)

st.sidebar.write(
    "**Classification Threshold:**",
    bundle["threshold"]
)

st.sidebar.info(

    "Model parameters and thresholds were frozen "
    "before held-out test evaluation."
)


# ============================================================
# APPLICATION TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([

    "Individual Prediction",

    "Batch Prediction",

    "Model Performance",

    "Research Limitations"
])


# ============================================================
# INDIVIDUAL PREDICTION
# ============================================================

with tab1:

    st.subheader("Enter Research Input")

    patient_input = {}

    with st.form(
        key=f"prediction_form_{selected_role}"
    ):

        columns = st.columns(2)

        for index, feature in enumerate(
            bundle["features"]
        ):

            rules = bundle["input_schema"][feature]

            with columns[index % 2]:

                if rules["type"] == "integer":

                    patient_input[feature] = (
                        st.number_input(

                            feature,

                            min_value=rules["minimum"],

                            max_value=rules["maximum"],

                            value=min(
                                max(40, rules["minimum"]),
                                rules["maximum"]
                            ),

                            step=1
                        )
                    )

                else:

                    patient_input[feature] = st.selectbox(

                        feature,

                        rules["allowed_values"]
                    )

        submitted = st.form_submit_button(
            "Generate Research Prediction"
        )

    if submitted:

        try:

            result = predict_osteoporosis(

                patient_input,

                role=selected_role,

                model_bundle=bundle
            )

            row = result.iloc[0]

            probability = row[
                "Estimated Positive Probability"
            ]

            predicted_class = int(
                row["Predicted Class"]
            )

            st.divider()

            st.subheader("Classification Result")

            col1, col2, col3 = st.columns(3)

            col1.metric(

                "Predicted Class",

                predicted_class
            )

            col2.metric(

                "Estimated Positive Probability",

                f"{probability:.2%}"
            )

            col3.metric(

                "Classification Threshold",

                f"{bundle['threshold']:.2f}"
            )

            st.info(

                f"Model output: "
                f"{row['Predicted Status']}"
            )

            st.progress(float(probability))

            if patient_input["Age"] <= 38:

                st.warning(

                    "This age falls within the overlapping "
                    "age population. The primary model "
                    "demonstrated limited positive-case "
                    "detection in this subgroup."
                )

            else:

                st.warning(

                    "All supplied dataset observations above "
                    "age 38 belonged to the positive class. "
                    "This dataset pattern must not be "
                    "interpreted as a clinical rule."
                )

            st.caption(

                "The estimated probability is a model score "
                "derived from the supplied research dataset. "
                "It is not a clinically calibrated personal "
                "disease probability."
            )

            st.dataframe(
                result,
                use_container_width=True
            )

            st.download_button(

                "Download Prediction",

                data=result.to_csv(
                    index=False
                ).encode("utf-8"),

                file_name="individual_prediction.csv",

                mime="text/csv"
            )

        except Exception as error:

            st.error(str(error))


# ============================================================
# BATCH PREDICTION
# ============================================================

with tab2:

    st.subheader("Batch CSV Prediction")

    st.write(

        "Upload a CSV containing the required "
        "predictors for the selected model."
    )

    st.write(
        "**Required columns:**",
        ", ".join(bundle["features"])
    )

    template = pd.DataFrame(
        columns=bundle["features"]
    )

    st.download_button(

        "Download CSV Template",

        data=template.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="prediction_template.csv",

        mime="text/csv"
    )

    uploaded_file = st.file_uploader(

        "Upload CSV File",

        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_data = pd.read_csv(

                uploaded_file,

                keep_default_na=False,

                na_values=[""]
            )

            st.write("Input Preview")

            st.dataframe(
                batch_data.head(10),
                use_container_width=True
            )

            if st.button("Generate Batch Predictions"):

                batch_results = predict_osteoporosis(

                    batch_data,

                    role=selected_role,

                    model_bundle=bundle
                )

                positive_count = int(

                    batch_results[
                        "Predicted Class"
                    ].sum()
                )

                negative_count = (
                    len(batch_results) - positive_count
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Observations",
                    len(batch_results)
                )

                col2.metric(
                    "Predicted Positive",
                    positive_count
                )

                col3.metric(
                    "Predicted Negative",
                    negative_count
                )

                st.dataframe(

                    batch_results,

                    use_container_width=True
                )

                st.bar_chart(

                    batch_results[
                        "Predicted Status"
                    ].value_counts()
                )

                st.download_button(

                    "Download Batch Predictions",

                    data=batch_results.to_csv(
                        index=False
                    ).encode("utf-8"),

                    file_name="batch_predictions.csv",

                    mime="text/csv"
                )

        except Exception as error:

            st.error(str(error))


# ============================================================
# MODEL PERFORMANCE
# ============================================================

with tab3:

    st.subheader("Held-Out Test Performance")

    metrics = bundle["test_performance"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    col2.metric(
        "Precision",
        f"{metrics['precision']:.2%}"
    )

    col3.metric(
        "Recall",
        f"{metrics['recall']:.2%}"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "F1-score",
        f"{metrics['f1']:.4f}"
    )

    col5.metric(
        "Specificity",
        f"{metrics['specificity']:.2%}"
    )

    col6.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.4f}"
    )

    st.divider()

    col7, col8 = st.columns(2)

    col7.metric(
        "False Negatives",
        metrics["false_negatives"]
    )

    col8.metric(
        "False Positives",
        metrics["false_positives"]
    )

    performance_df = pd.DataFrame({

        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "Specificity",
            "ROC-AUC"
        ],

        "Value": [
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["specificity"],
            metrics["roc_auc"]
        ]
    })

    st.bar_chart(
        performance_df.set_index("Metric")
    )

    st.caption(

        "Performance was measured on 393 held-out "
        "observations from the supplied dataset."
    )


# ============================================================
# RESEARCH LIMITATIONS
# ============================================================

with tab4:

    st.subheader("Research Findings and Limitations")

    metadata = bundle["project_metadata"]

    st.markdown(

        "**Primary Model:** Age-only Decision Tree"
    )

    st.markdown(

        "**Primary Held-Out Test F1:** 0.9081"
    )

    st.markdown(

        "**Unseen-Age Validation F1:** 0.7729"
    )

    st.markdown(

        "**Overlapping-Age Test Recall:** 37.74%"
    )

    for limitation in metadata["limitations"]:

        st.markdown(f"- {limitation}")

    st.warning(

        "External validation on representative clinical "
        "data is necessary before considering any "
        "healthcare application."
    )

st.divider()

st.caption(

    "Predicting Osteoporosis Risk | "
    "Machine Learning Research Demonstration | "
    "Model Version 1.0.0"
)
