import streamlit as st

from rag_pipeline import (
    ask_question,
    get_available_metadata,
    get_knowledge_base_stats
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Campus Placement RAG",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #888888;
        margin-bottom: 25px;
    }

    .source-card {
        padding: 10px;
        border-radius: 8px;
        border: 1px solid #444444;
        margin-bottom: 8px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# KNOWLEDGE BASE DATA
# ============================================================

stats = get_knowledge_base_stats()

companies, document_types = (
    get_available_metadata()
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("📚 Knowledge Base")

    st.write(
        "Ask questions about placement documents "
        "stored in the knowledge base."
    )

    st.divider()

    st.subheader("🏢 Companies")

    for company in companies:

        st.write(
            f"• {company}"
        )

    st.divider()

    st.subheader("📄 Document Types")

    for document_type in document_types:

        st.write(
            f"• {document_type}"
        )

    st.divider()

    st.subheader("⚙️ RAG Pipeline")

    st.write("📄 PDF Extraction")
    st.write("✂️ Text Chunking")
    st.write("🔢 Embeddings")
    st.write("🗄️ ChromaDB")
    st.write("🔎 Semantic Retrieval")
    st.write("🤖 LLM Generation")

    st.divider()

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🎓 Campus Placement RAG Assistant'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered placement preparation assistant '
    'grounded in your documents.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# KNOWLEDGE BASE STATISTICS
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "📄 Documents",
        stats["documents"]
    )


with col2:

    st.metric(
        "📑 Pages",
        stats["pages"]
    )


with col3:

    st.metric(
        "🧩 Chunks",
        stats["chunks"]
    )


st.divider()


# ============================================================
# EXAMPLE QUESTIONS
# ============================================================

if not st.session_state.messages:

    st.subheader("💡 Try asking")

    example_questions = [
        "What are the eligibility requirements for TCS?",
        "What SQL topics should I prepare for TCS interviews?",
        "What are the academic requirements?",
        "What interview topics should I prepare?"
    ]

    example_columns = st.columns(2)

    for i, example in enumerate(
        example_questions
    ):

        with example_columns[i % 2]:

            if st.button(
                example,
                use_container_width=True
            ):

                st.session_state[
                    "pending_question"
                ] = example

                st.rerun()


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            with st.expander(
                "📚 Sources"
            ):

                for source in message["sources"]:

                    st.write(
                        f"📄 {source['source']} "
                        f"— Page {source['page']}"
                    )


# ============================================================
# CHAT INPUT
# ============================================================

pending_question = st.session_state.pop(
    "pending_question",
    ""
)


question = st.chat_input(
    "Ask about eligibility, interviews, SQL, DSA..."
)


# ============================================================
# HANDLE EXAMPLE QUESTION
# ============================================================

if pending_question:

    question = pending_question


# ============================================================
# PROCESS QUESTION
# ============================================================

if question:

    # --------------------------------------------------------
    # USER MESSAGE
    # --------------------------------------------------------

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(
            question
        )


    # --------------------------------------------------------
    # RAG RESPONSE
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching placement documents..."
        ):

            try:

                answer, sources = ask_question(
                    question
                )

                st.markdown(
                    answer
                )


                # --------------------------------------------
                # SOURCES
                # --------------------------------------------

                if sources:

                    with st.expander(
                        "📚 Sources"
                    ):

                        for source in sources:

                            st.write(
                                f"📄 {source['source']} "
                                f"— Page {source['page']}"
                            )


                # --------------------------------------------
                # SAVE RESPONSE
                # --------------------------------------------

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })


            except Exception as e:

                st.error(
                    "Something went wrong while "
                    "processing your question."
                )

                st.exception(e)