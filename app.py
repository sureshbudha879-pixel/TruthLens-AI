
import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path
from src.analysis_engine import TruthLensEngine
from src.validation import validate_review, assess_reliability

st.set_page_config(
    page_title="TruthLens AI",
    page_icon="🛡️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

@st.cache_resource
def load_engine():
    return TruthLensEngine(ROOT)

required_artifacts = [
    ROOT / "models" / "svm_pipeline.joblib",
    ROOT / "models" / "label_map.json",
    ROOT / "models" / "distilbert_model" / "config.json",
    ROOT / "models" / "distilbert_model" / "model.safetensors",
    ROOT / "vector_database" / "reviews.index",
    ROOT / "vector_database" / "review_metadata.csv"
]

missing_artifacts = [
    str(path.relative_to(ROOT))
    for path in required_artifacts
    if not path.is_file()
]

if missing_artifacts:
    st.title("TruthLens AI")
    st.warning(
        "This source-code release requires external "
        "model and database artifacts."
    )
    st.write("Missing required artifacts:")
    for artifact in missing_artifacts:
        st.code(artifact)
    st.info(
        "See README.md for installation requirements "
        "and artifact availability."
    )
    st.stop()

try:
    engine = load_engine()
except Exception:
    st.error(
        "AI engine initialization failed. "
        "Check model artifacts, dependencies "
        "and authorized Hugging Face access."
    )
    st.stop()


st.sidebar.title("🛡️ TruthLens AI")
st.sidebar.caption("Intelligent Review Forensics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Review Analyzer",
        "Model Analytics",
        "About"
    ]
)

st.sidebar.divider()
st.sidebar.success("AI Engine Loaded")
st.sidebar.write("Device:", str(engine.device))
st.sidebar.write("Indexed reviews:", engine.index.ntotal)

if page == "Overview":

    st.title("TruthLens AI")
    st.subheader("Explainable Review Intelligence Platform")

    st.write(
        "Analyze potentially deceptive review patterns "
        "using machine learning, transformers, "
        "semantic search and explainable AI."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Indexed Reviews", engine.index.ntotal)
    c2.metric("AI Classifiers", 2)
    c3.metric("SVM Test Accuracy", "89.69%")
    c4.metric("DistilBERT Test Accuracy", "88.44%")

    st.divider()

    st.subheader("System Capabilities")

    c1, c2 = st.columns(2)

    with c1:
        st.info("Machine Learning Classification")
        st.info("DistilBERT Deep Learning")
        st.info("Semantic Similarity Search")

    with c2:
        st.info("Explainable AI")
        st.info("Dual Model Agreement")
        st.info("FAISS Vector Retrieval")
        st.info("Reliability Guard")

elif page == "Review Analyzer":

    st.title("Review Intelligence Analyzer")

    review = st.text_area(
        "Enter a hotel review",
        height=220,
        placeholder="Paste a hotel review here..."
    )

    top_k = st.slider(
        "Number of similar reviews",
        1, 10, 5
    )

    if st.button(
        "Analyze Review",
        type="primary",
        use_container_width=True
    ):

        st.session_state.pop("result", None)

        valid, message = validate_review(review)

        if not valid:
            st.warning(message)

        else:
            with st.spinner("Analyzing review..."):
                try:
                    analysis = engine.analyze_review(review, top_k)

                    analysis["assessment"] = assess_reliability(
                        analysis
                    )

                    st.session_state["result"] = analysis

                except Exception as e:
                    st.error("Review analysis failed. Please try again.")
                    print("Analysis error:", repr(e))

    if "result" in st.session_state:

        result = st.session_state["result"]

        st.caption("Analyzed review:")
        st.write(result["review"])

        st.subheader("AI Assessment")

        assessment = result["assessment"]

        if assessment.startswith("Possibly outside"):
            st.warning(assessment)
            st.caption(
                "This system is designed for hotel reviews. "
                "The predictions below may not be reliable."
            )

        elif assessment.startswith("Uncertain"):
            st.warning(assessment)

        elif assessment == "Deceptive linguistic pattern":
            st.error(assessment)

        elif assessment == "Truthful linguistic pattern":
            st.success(assessment)

        else:
            st.info(assessment)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Linear SVM",
            result["svm_prediction"].title()
        )

        c2.metric(
            "DistilBERT",
            result["distilbert_prediction"].title()
        )

        c3.metric(
            "Model Agreement",
            "Yes" if result["model_agreement"] else "No"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "SVM Decision Score",
            f'{result["svm_decision_score"]:.4f}'
        )

        c2.metric(
            "DistilBERT Model Score",
            f'{result["distilbert_model_score"]:.2%}'
        )

        c3.metric(
            "Maximum Similarity",
            f'{result["max_similarity"]:.3f}'
        )

        st.divider()

        st.subheader("Explainable AI")

        explanation = result["explanation"]

        fig = px.bar(
            explanation,
            x="contribution",
            y="feature",
            color="supports_class",
            orientation="h",
            color_discrete_map={
                "deceptive": "#ef4444",
                "truthful": "#10b981"
            },
            title="SVM Feature Contributions"
        )

        fig.update_layout(
            yaxis={"autorange": "reversed"}
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        with st.expander("Detailed feature analysis"):
            st.dataframe(
                explanation,
                use_container_width=True
            )

        st.divider()

        st.subheader("Semantic Similarity Search")

        st.write(result["similarity_flag"])

        st.dataframe(
            result["similar_reviews"],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Similar Reviews",
            result["similar_reviews"].to_csv(index=False),
            file_name="similar_reviews.csv",
            mime="text/csv"
        )

        st.warning(
            "Model predictions and semantic similarity "
            "are indicators, not proof of deception."
        )

elif page == "Model Analytics":

    st.title("Model Performance Analytics")

    comparison = pd.read_csv(
        ROOT / "assets" / "final_model_comparison.csv"
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    chart_data = comparison.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Macro F1"],
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        chart_data,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Model Performance Comparison"
    )

    fig.update_yaxes(
        range=[0, 1],
        tickformat=".0%"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Results are based on the project hotel-review "
        "benchmark, not independently verified real-world accuracy."
    )

elif page == "About":

    st.title("About TruthLens AI")

    st.markdown("""
    ### Developer
    Suresh Budha

    ### Technology Stack
    - Python
    - Scikit-learn
    - Linear SVM
    - DistilBERT
    - PyTorch
    - Sentence Transformers
    - FAISS
    - Streamlit
    - Plotly

    ### Project Objective
    Identify potentially deceptive linguistic patterns
    and provide interpretable review intelligence.

    ### Limitations
    The system cannot independently verify whether a
    reviewer is telling the truth. Model scores are
    not calibrated probabilities of deception.
    """)

st.sidebar.divider()
st.sidebar.caption("TruthLens AI | Version 1.1")
