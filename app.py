import os
import streamlit as st
from rag_core import RagEngine

st.set_page_config(page_title="Freshservice API RAG (Free)", layout="wide")

st.title("Freshservice API RAG (Free & Local)")
st.write("Ask anything about the Freshservice API. Answers are grounded in your scraped docs and include citations + confidence.")

# Sidebar config
with st.sidebar:
    index_path = st.text_input("FAISS index path", "data/index.faiss")
    store_path = st.text_input("Store path", "data/store.json")

    model_name = st.text_input("LLM (HF)", os.getenv("HF_MODEL", "microsoft/Phi-3.5-mini-instruct"))
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    top_k = st.slider("Top-K chunks", 1, 10, 3, 1)

    if st.button("Load/Reload RAG"):
        st.session_state["engine"] = RagEngine(index_path, store_path, k=top_k)

# Auto-load if not in session
if "engine" not in st.session_state and os.path.exists("data/index.faiss"):
    st.session_state["engine"] = RagEngine("data/index.faiss", "data/store.json")

# User query
query = st.text_input("Your question", "Give me the curl command to create a ticket.")
submit = st.button("Ask")

if submit and query:
    engine = st.session_state.get("engine")
    if not engine:
        st.error("⚠️ Load the RAG from the sidebar first.")
    else:
        result = engine.answer(query)

        st.subheader("Answer")
        st.write(result["answer"])

        st.subheader(f"Confidence: {result['confidence']:.3f}")
        with st.expander("Cited sources"):
            for i, source in enumerate(result["sources"], 1):
                st.markdown(f"**[{i}]** {source}")
