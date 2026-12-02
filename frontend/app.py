import os
import streamlit as st
import requests

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

DEFAULT_BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860")

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Aurora Stays - Hotel Policy Assistant",
    page_icon="🏨",
    layout="wide"
)

# ---------------------------------------------------------
# Sidebar - Model parameters & Connection
# ---------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Parameters")

    backend_url = st.text_input(
        "Backend URL",
        value=DEFAULT_BACKEND_URL,
        help="URL of the running Flask backend API"
    )

    k = st.slider(
        "k (chunks to retrieve)",
        min_value=1,
        max_value=10,
        value=4,
        help="Number of relevant chunks fetched from the vector store."
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="Higher values make output more creative; lower values make it more focused."
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=64,
        max_value=2048,
        value=512,
        step=64,
        help="Maximum number of tokens in the generated answer."
    )

    st.markdown("---")
    st.markdown("**Sample Benchmark Queries:**")
    samples = [
        "What time can I check in at ASH-CHI Loop?",
        "Is breakfast free at the Miami Brickell property?",
        "What is the pet fee and policy at Seattle Waterfront?",
        "What is the cancellation deadline for Flexible reservations?",
        "What is the fee for smoking in a room?"
    ]
    for sample in samples:
        if st.button(sample, key=f"btn_{hash(sample)}"):
            st.session_state["query_input"] = sample

# ---------------------------------------------------------
# Main area
# ---------------------------------------------------------

st.title("🏨 Aurora Stays Policy Assistant")
st.write("Ask natural-language questions grounded in verified AuroraStay hotel policies and property guidelines.")

# ---------------------------------------------------------
# Response type selection
# ---------------------------------------------------------

response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)

# ---------------------------------------------------------
# Query input
# ---------------------------------------------------------

default_val = st.session_state.get("query_input", "")
query = st.text_input(
    "Your question",
    value=default_val,
    placeholder="e.g., Is breakfast free at the Miami Brickell property?"
)

# ---------------------------------------------------------
# Submit
# ---------------------------------------------------------

if st.button("Submit", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        # Pick endpoint
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner("Retrieving verified policies and formulating answer..."):
                target_url = backend_url.rstrip("/") + endpoint
                response = requests.post(target_url, json=payload, timeout=60)

            if response.status_code == 200:
                result = response.json()

                # -- Answer only --------------------------------
                if response_type == "Answer only":
                    st.subheader("Answer")
                    st.markdown(result.get("answer", "No answer returned."))

                # -- Answer + Relevant Chunks -------------------
                else:
                    st.subheader("Answer")
                    st.markdown(result.get("answer", "No answer returned."))

                    st.subheader("Relevant Chunks")
                    chunks = result.get("relevant_chunks", [])
                    if not chunks:
                        st.info("No policy chunks were retrieved for this query.")
                    for i, chunk in enumerate(chunks, start=1):
                        with st.expander(f"Chunk {i}"):
                            st.text(chunk)

            elif response.status_code == 503:
                error_data = response.json()
                st.warning(f"Backend Service Notice: {error_data.get('error')}")
            else:
                st.error(
                    f"Unable to get a response from the RAG API. "
                    f"Status code: {response.status_code}"
                )

        except requests.exceptions.RequestException as e:
            st.error(
                f"Unable to connect to the RAG API at `{backend_url}`. "
                "Please make sure the backend service is running or check the port forwarded URL."
            )
