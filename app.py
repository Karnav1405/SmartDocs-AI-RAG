"""
SmartDocs AI — Main Streamlit Application
A Retrieval-Augmented Generation System for Research and Document Intelligence.
Runs 100% locally with Ollama, ChromaDB, and Sentence Transformers.
"""

import os
import shutil
import tempfile
import streamlit as st

from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.rag_engine import RAGEngine

# Page Configuration
st.set_page_config(
    page_title="SmartDocs AI — Research Intelligence System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #616161;
        margin-bottom: 1.5rem;
    }
    .citation-card {
        background-color: #f8f9fa;
        border-left: 4px solid #1E88E5;
        padding: 0.8rem;
        border-radius: 4px;
        margin-bottom: 0.5rem;
        font-size: 0.9rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        background-color: #E8F5E9;
        color: #2E7D32;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_filenames" not in st.session_state:
    st.session_state.uploaded_filenames = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStoreManager(persist_directory="chroma_db")


# Sidebar Configurations
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=64)
    st.markdown("### **SmartDocs AI Control**")
    st.markdown("<span class='status-badge'>⚡ 100% Local Inference (₹0)</span>", unsafe_allow_html=True)
    st.divider()

    st.subheader("🤖 Local LLM Settings")
    selected_model = st.selectbox(
        "Ollama Model",
        options=["qwen2.5:3b", "llama3.2:3b", "phi3:mini", "qwen2.5:7b"],
        index=0,
        help="Make sure this model is pulled in Ollama (e.g. `ollama run qwen2.5:3b`)."
    )

    temperature = st.slider("Temperature (Creativity vs Strictness)", 0.0, 1.0, 0.1, 0.05)
    top_k = st.slider("Retrieved Context Chunks (Top-K)", 1, 8, 4)

    st.divider()
    st.subheader("📄 Document Ingestion")
    chunk_size = st.number_input("Chunk Size (characters)", min_value=200, max_value=2000, value=800, step=100)
    chunk_overlap = st.number_input("Chunk Overlap", min_value=0, max_value=500, value=150, step=25)

    uploaded_files = st.file_uploader(
        "Upload Research Papers / PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("📥 Index Uploaded PDFs", type="primary", use_container_width=True):
            with st.spinner("Extracting text, chunking, and computing embeddings..."):
                processor = DocumentProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                all_new_chunks = []
                temp_dir = tempfile.mkdtemp()

                try:
                    for up_file in uploaded_files:
                        temp_path = os.path.join(temp_dir, up_file.name)
                        with open(temp_path, "wb") as f:
                            f.write(up_file.getbuffer())
                        chunks = processor.process_pdf(temp_path)
                        all_new_chunks.extend(chunks)
                        if up_file.name not in st.session_state.uploaded_filenames:
                            st.session_state.uploaded_filenames.append(up_file.name)

                    added_count = st.session_state.vector_store.add_documents(all_new_chunks)
                    st.success(f"Indexed {added_count} chunks from {len(uploaded_files)} PDF(s)!")
                finally:
                    shutil.rmtree(temp_dir, ignore_errors=True)

    st.divider()
    doc_count = st.session_state.vector_store.count()
    st.metric("Total Indexed Chunks in DB", doc_count)

    if st.button("🗑️ Reset Vector Database", use_container_width=True):
        st.session_state.vector_store.clear()
        st.session_state.uploaded_filenames = []
        st.session_state.messages = []
        st.rerun()


# Initialize RAG Engine
rag_engine = RAGEngine(
    vector_store=st.session_state.vector_store,
    model_name=selected_model,
    temperature=temperature,
    top_k=top_k
)


# Header Area
st.markdown("<div class='main-title'>SmartDocs AI</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-title'>Retrieval-Augmented Generation for Research & Document Intelligence with Exact Page Citations</div>",
    unsafe_allow_html=True
)

# Navigation Tabs
tab_qa, tab_summary, tab_compare, tab_inspector = st.tabs([
    "💬 Document Q&A (RAG)",
    "📝 Paper Summarizer",
    "⚖️ Cross-Paper Comparison",
    "🔍 Vector Index Inspector"
])


# ----------------------------------------------------------------------
# TAB 1: Document Q&A (RAG)
# ----------------------------------------------------------------------
with tab_qa:
    st.markdown("Ask natural language questions about your uploaded documents. Answers are strictly grounded with page-level citations.")

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("📚 Source Citations & References", expanded=False):
                    for idx, src in enumerate(msg["sources"], 1):
                        st.markdown(f"**[{idx}] {src['source']} — Page {src['page']}**")
                        st.caption(f"Snippet: {src['preview']}")

    # User Query Input
    if prompt := st.chat_input("Ask a question about the papers (e.g. 'What methodology was used and what were the findings?')..."):
        # Display user question
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Generate response using local RAG engine
        with st.chat_message("assistant"):
            if st.session_state.vector_store.count() == 0:
                warning_msg = "⚠️ No documents indexed yet. Please upload a PDF in the left sidebar or load the sample paper."
                st.warning(warning_msg)
                st.session_state.messages.append({"role": "assistant", "content": warning_msg})
            else:
                with st.spinner(f"Retrieving context & running local {selected_model}..."):
                    try:
                        result = rag_engine.answer_question(prompt)
                        answer = result["answer"]
                        sources = result["sources"]

                        st.markdown(answer)

                        if sources:
                            with st.expander("📚 Verified Source Citations & References", expanded=True):
                                for idx, src in enumerate(sources, 1):
                                    st.markdown(f"**[{idx}] `{src['source']}` — Page {src['page']}**")
                                    st.caption(f"\"{src['preview']}\"")

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })
                    except Exception as e:
                        error_str = str(e)
                        if "Connection" in error_str or "11434" in error_str:
                            st.error("🚨 Could not reach Ollama! Please make sure Ollama is running (`ollama serve`).")
                        else:
                            st.error(f"Error generating answer: {error_str}")


# ----------------------------------------------------------------------
# TAB 2: Document Summarizer
# ----------------------------------------------------------------------
with tab_summary:
    st.subheader("Generate Structured Academic Summary")
    st.markdown("Produces an executive summary including objectives, methodology, key findings, and conclusions.")

    if not st.session_state.uploaded_filenames:
        # Check if sample paper exists
        if os.path.exists("data/sample_research_paper.pdf"):
            available_docs = ["sample_research_paper.pdf"]
        else:
            available_docs = []
    else:
        available_docs = st.session_state.uploaded_filenames

    if not available_docs:
        st.info("Upload at least one PDF to generate an academic summary.")
    else:
        target_doc = st.selectbox("Select Document to Summarize", options=available_docs)
        if st.button("✨ Generate Summary", type="primary"):
            with st.spinner("Synthesizing document sections with local LLM..."):
                try:
                    summary = rag_engine.summarize_document(target_doc)
                    st.markdown("### Executive Summary")
                    st.markdown(summary)
                except Exception as e:
                    st.error(f"Summarization error: {e}")


# ----------------------------------------------------------------------
# TAB 3: Cross-Paper Comparison
# ----------------------------------------------------------------------
with tab_compare:
    st.subheader("Cross-Document Comparison")
    st.markdown("Compare methodologies, hardware profiles, datasets, and outcomes between two research papers.")

    if len(available_docs) < 2:
        st.info("Upload at least 2 PDF documents to enable cross-paper comparative analysis.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            paper_a = st.selectbox("Paper A", options=available_docs, index=0)
        with col2:
            paper_b = st.selectbox("Paper B", options=available_docs, index=1)

        compare_topic = st.text_input(
            "Comparison Topic / Focus",
            value="Methodology, Architecture, and Experimental Results"
        )

        if st.button("⚖️ Compare Papers", type="primary"):
            with st.spinner("Analyzing and comparing findings across both documents..."):
                try:
                    comparison = rag_engine.compare_documents(paper_a, paper_b, topic=compare_topic)
                    st.markdown("### Comparative Analysis")
                    st.markdown(comparison)
                except Exception as e:
                    st.error(f"Comparison error: {e}")


# ----------------------------------------------------------------------
# TAB 4: Vector Index Inspector
# ----------------------------------------------------------------------
with tab_inspector:
    st.subheader("ChromaDB Vector Store Inspector")
    st.markdown("Inspect raw chunk embeddings, document metadata, and similarity search distance scores for academic evaluation.")

    inspect_query = st.text_input("Test Retrieval Query", value="system architecture and dense embeddings")
    inspect_k = st.slider("Inspect Top-K Chunks", 1, 10, 4)

    if st.button("Run Vector Retrieval Test"):
        with st.spinner("Retrieving from ChromaDB..."):
            results = st.session_state.vector_store.similarity_search_with_score(inspect_query, k=inspect_k)
            st.write(f"Retrieved **{len(results)}** chunks for query: *'{inspect_query}'*")

            for rank, (doc, score) in enumerate(results, 1):
                with st.expander(f"Rank {rank} | Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')} | Distance: {score:.4f}", expanded=True):
                    st.markdown(f"**Chunk ID:** `{doc.metadata.get('chunk_id')}`")
                    st.text_area(f"Chunk Content #{rank}", doc.page_content, height=120, disabled=True)
