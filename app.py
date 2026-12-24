
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Page configuration

st.set_page_config(
    page_title="Trustworthy Review Intelligence",
    page_icon="🎬",
    layout="wide"
)

PROJECT_PATH = Path(__file__).resolve().parent


# Load backend only once per application process

@st.cache_resource
def load_backend():
    import backend
    return backend


@st.cache_data
def load_csv(filename):
    return pd.read_csv(PROJECT_PATH / filename)


# Sidebar navigation

st.sidebar.title("Review Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Sentiment Analysis",
        "Review Q&A",
        "Model Performance",
        "Responsible AI"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "COMP-441 | Natural Language Processing\n\n"
    "Complex Computing Problem"
)

st.sidebar.caption(
    "IMDb Movie Review Dataset"
)


# ==========================================
# PAGE 1: HOME
# ==========================================

if page == "Home":

    st.title("Trustworthy Review Intelligence")

    st.subheader(
        "Sentiment Analysis and Retrieval-Augmented "
        "Question Answering System"
    )

    st.write(
        "An NLP application for analyzing movie reviews, "
        "answering questions using retrieved evidence, "
        "and evaluating responsible AI practices."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Sentiment Models", 4)
    col2.metric("Retrievers", 2)
    col3.metric("Sentiment Classes", 2)
    col4.metric("Bias Sentence Pairs", 20)

    st.divider()

    st.subheader("System Features")

    st.markdown("""
    - Sentiment classification using four NLP models.
    - Evidence-based review question answering.
    - Review ID citations and answer abstention.
    - Personal information detection and masking.
    - Model performance comparison.
    - Identity-term bias evaluation.
    """)

    st.info(
        "Select a page from the sidebar to explore the system."
    )


# ==========================================
# PAGE 2: SENTIMENT ANALYSIS
# ==========================================

elif page == "Sentiment Analysis":

    st.title("Sentiment Analysis")

    st.write(
        "Enter a movie review and select a sentiment classifier."
    )

    review = st.text_area(
        "Enter movie review",
        height=180,
        placeholder="Write your movie review here..."
    )

    model_name = st.selectbox(
        "Select classifier",
        [
            "Lexicon",
            "Naive Bayes",
            "LSTM",
            "DistilBERT"
        ],
        index=3
    )

    if st.button(
        "Analyze Sentiment",
        type="primary"
    ):

        if not review.strip():

            st.warning("Please enter a movie review.")

        else:

            with st.spinner("Analyzing review..."):

                backend = load_backend()

                # Privacy protection before inference

                protected_review = backend.protect_input(
                    review
                )

                label, score = backend.predict_bias_sentiment(
                    protected_review,
                    model_name
                )

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:

                if label == "positive":
                    st.success("Positive Sentiment")
                else:
                    st.error("Negative Sentiment")

            with col2:

                if model_name == "Lexicon":

                    st.metric(
                        "Lexicon Sentiment Score",
                        f"{score:.4f}"
                    )

                else:

                    st.metric(
                        "Positive-Class Probability",
                        f"{score * 100:.2f}%"
                    )

            st.write("Selected model:", model_name)

            st.subheader("Privacy-Protected Input")

            st.text(protected_review)

            if protected_review != review:

                st.info(
                    "Potential personal information "
                    "was detected and masked."
                )

            else:

                st.info(
                    "No personal information was detected "
                    "by the privacy filter."
                )

            st.caption(
                "The classifiers support positive and negative "
                "sentiment only. Neutral inputs are assigned "
                "to one of these two classes."
            )


# ==========================================
# PAGE 3: REVIEW QUESTION ANSWERING
# ==========================================

elif page == "Review Q&A":

    st.title("Review Question Answering")

    st.write(
        "Ask questions about movie reviews using "
        "Retrieval-Augmented Generation."
    )

    question = st.text_area(
        "Enter your question",
        height=100,
        placeholder="What do reviewers say about acting?"
    )

    retriever_name = st.selectbox(
        "Select retriever",
        ["TF-IDF", "Word2Vec"]
    )

    if st.button(
        "Generate Answer",
        type="primary"
    ):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner(
                "Retrieving evidence and generating answer..."
            ):

                backend = load_backend()

                protected_question = backend.protect_input(
                    question
                )

                retriever_key = (
                    "tfidf"
                    if retriever_name == "TF-IDF"
                    else "word2vec"
                )

                result = backend.generate_final_rag_answer(
                    protected_question,
                    retriever=retriever_key,
                    k=5
                )

                if retriever_key == "tfidf":

                    retrieved = backend.retrieve_tfidf(
                        protected_question, k=5
                    )

                else:

                    retrieved = backend.retrieve_word2vec(
                        protected_question, k=5
                    )

            st.subheader("Generated Answer")

            safe_answer = backend.protect_output(
                result["answer"]
            )

            if result["abstained"]:

                st.warning(safe_answer)

            else:

                st.write(safe_answer)

                st.subheader("Cited Review IDs")

                for review_id in result["cited_review_ids"]:

                    st.code(review_id)

            st.write(
                "Abstained:",
                "Yes" if result["abstained"] else "No"
            )

            st.subheader("Top 5 Retrieved Reviews")

            for _, row in retrieved.iterrows():

                with st.expander(
                    f"Rank {row['rank']} — {row['review_id']}"
                ):

                    st.write(
                        "Similarity score:",
                        round(float(row["similarity_score"]), 4)
                    )

                    st.text(
                        backend.protect_output(
                            str(row["rag_text"])
                        )
                    )

            st.caption(
                "Answers are based on indexed training reviews. "
                "Retrieved evidence may be incomplete or irrelevant."
            )


# ==========================================
# PAGE 4: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("Model Performance")

    predictions = load_csv("predictions.csv")

    records = []

    # Calculate metrics separately for every model and seed

    for (model, seed), group in predictions.groupby(
        ["model", "seed"]
    ):

        y_true = group["true_label"]
        y_pred = group["predicted_label"]

        records.append({
            "Model": model,
            "Seed": seed,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Macro Precision": precision_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            ),
            "Macro Recall": recall_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            ),
            "Macro F1": f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        })

    metrics_df = pd.DataFrame(records)

    summary = metrics_df.groupby(
        "Model"
    )[
        [
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro F1"
        ]
    ].mean().reset_index()

    st.subheader("Held-Out Test Performance")

    st.dataframe(
        summary.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        summary.set_index("Model")[
            ["Accuracy", "Macro F1"]
        ]
    )

    with st.expander("Individual Seed Results"):

        st.dataframe(
            metrics_df.round(4),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Neural model results are averaged across saved seeds. "
        "Metrics are calculated directly from predictions.csv."
    )

    retrieval_summary_path = (
        PROJECT_PATH / "retrieval_hit_rate_summary.csv"
    )

    if retrieval_summary_path.exists():

        st.subheader("RAG Retrieval Performance")

        st.dataframe(
            load_csv("retrieval_hit_rate_summary.csv"),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Word2Vec weighting was revised after initial "
            "evaluation. Its revised results are exploratory, "
            "not an independent held-out evaluation."
        )


# ==========================================
# PAGE 5: RESPONSIBLE AI
# ==========================================

elif page == "Responsible AI":

    st.title("Responsible AI Analysis")

    st.subheader("Identity-Term Bias Evaluation")

    bias_summary = load_csv("bias_summary.csv")

    identity_summary = load_csv(
        "identity_bias_summary.csv"
    )

    st.dataframe(
        bias_summary.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        bias_summary.set_index("Model")[
            "Flip_Rate_Percentage"
        ]
    )

    st.subheader("Identity-Pair Results")

    st.dataframe(
        identity_summary.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Prediction flips indicate potential identity-term "
        "sensitivity on the tested templates. They do not "
        "establish general demographic bias."
    )

    st.divider()

    st.subheader("Privacy Protection")

    st.write(
        "The system uses regular expressions and named "
        "entity recognition to detect names, email "
        "addresses and phone numbers."
    )

    privacy_text = st.text_area(
        "Test privacy protection using synthetic information",
        placeholder="My name is John Smith. "
                    "My email is john@example.com."
    )

    if st.button("Protect Personal Information"):

        if privacy_text.strip():

            backend = load_backend()

            protected = backend.protect_input(
                privacy_text
            )

            st.subheader("Protected Text")

            st.text(protected)

        else:

            st.warning("Please enter synthetic text.")

    st.subheader("System Limitations")

    st.markdown("""
    - Binary sentiment classification does not support
      a separate neutral class.
    - Identity substitution may change model predictions.
    - Privacy detection may miss personal information
      or mask non-sensitive names.
    - RAG answers may contain irrelevant evidence.
    - Review citations do not guarantee answer correctness.
    - Model performance may differ outside the IMDb domain.
    """)


# Footer

st.divider()

st.caption(
    "Trustworthy Review Intelligence | COMP-441 NLP CCP"
)
