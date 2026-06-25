import os
import streamlit as st
from dotenv import load_dotenv
from ingest import ingest_pdf
from retriever import load_vectorstore, ask_question

# Load env variables
load_dotenv()

# Page config
st.set_page_config(page_title="DocBot - PDF Assistant",page_icon="🧠",layout="wide")

# ---------------- CUSTOM STYLING ----------------
st.markdown("""
<style>

/* Sidebar background */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a, #1e293b);
    color: white;
}

/* Sidebar title */
.sidebar-title {
    text-align: center;
    font-size: 22px;
    font-weight: bold;
    margin-top: 10px;
}

/* Sidebar subtitle */
.sidebar-subtitle {
    text-align: center;
    font-size: 14px;
    color: #cbd5f5;
    margin-bottom: 30px;
}


/* File item */
.file-item {
    background-color: #334155;
    padding: 10px;
    border-radius: 8px;
    margin-bottom: 8px;
    font-size: 14px;
    color: white;
}

/* upload button text visibility */
[data-testid="stFileUploadDropzone"] button {
    color: black;
    font-weight: 600;
}

/* Optional: light background for better contrast */
[data-testid="stFileUploadDropzone"] button {
    background-color: #e5e7eb !important;
}

[data-testid="stFileUploadDropzone"] button:hover {
    background-color: #d1d5db !important;
}

/* Clear Chat button RED */
div.stButton > button {
    background-color: #ef4444 !important;
    color: white !important;
    border-radius: 8px !important;
    border: none !important;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #dc2626 !important;
    color: white !important;
}

/* Main title */
.main-title {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #6b7280;
    margin-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------

# Session state is used to persist data across user interactions

# Stores chat messages (conversation history)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Stores FAISS vector database (loaded after ingestion)
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# Tracks which files are already processed (to avoid re-ingestion)
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []

# ---------------- SIDEBAR ----------------
with st.sidebar:
    # App title + subtitle in sidebar
    st.markdown("<div class='sidebar-title'>DocBot</div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-subtitle'>PDF Q&A Assistant</div>", unsafe_allow_html=True)

    st.markdown("📂 Upload Documents")
    
    # File uploader (accept multiple PDFs)
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],       #only pdf
        accept_multiple_files=True, # Allow multiple uploads
        label_visibility="collapsed"
    )

    # ---------------- FILE PROCESSING ----------------
    if uploaded_files:
        #  Filter only NEW files (avoid reprocessing same file)
        new_files = [
            file for file in uploaded_files
            if file.name not in st.session_state.ingested_files
        ]

        if new_files:

            os.makedirs("vectorstore/uploads", exist_ok=True)
            #  Save uploaded files locall
            file_paths = []

            for file in new_files:
                save_path = os.path.join("vectorstore/uploads", file.name)

                with open(save_path, "wb") as f:
                    file.seek(0)     # ensure file pointer is at start
                    f.write(file.read())

                file_paths.append(save_path)

            with st.spinner("Processing new PDFs..."):
                try:
                    # Process PDFs → update FAISS
                    new_vs = ingest_pdf(file_paths)

                    # No merge / reload needed
                    st.session_state.vectorstore = new_vs
                    #Track already processed files
                    st.session_state.ingested_files.extend(
                        [file.name for file in new_files]
                    )

                    st.success("✅ New PDFs added!")

                except Exception as e:
                    st.error(f"Error: {e}")

        else:
            st.info("✅ Files already loaded")

  
        # #Check if file already processed
        # if st.session_state.ingested_files != file_names:

        #     os.makedirs("vectorstore/uploads", exist_ok=True)
        #     file_paths = []
        
        #     # Save uploaded files locally
        #     for file in uploaded_files:
        #         save_path = os.path.join("vectorstore/uploads", file.name)

        #         with open(save_path, "wb") as f:
        #             f.write(file.read())

        #         file_paths.append(save_path)

        #     with st.spinner("Processing PDFs..."):
        #         try:
        #             ingest_pdf(file_paths)

        #             # Load FAISS vector database
        #             st.session_state.vectorstore = load_vectorstore()
                    
        #             # Store processed file names
        #             st.session_state.ingested_files = file_names
                    
        #             # Reset chat history for new documents
        #             st.session_state.chat_history = []

        #             st.success("✅ PDFs processed!")

        #         except Exception as e:
        #             st.error(f"Error: {e}")

        # else:
        #     st.info("✅ Files already loaded")

    # ---------------- LOADED FILES ----------------
    if st.session_state.ingested_files:
        st.markdown("### 📄 Loaded Files")

        for file in st.session_state.ingested_files:
            st.markdown(
                f"<div class='file-item'>✅ {file}</div>",
                unsafe_allow_html=True
            )

    # ---------------- CLEAR BUTTON ----------------
    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# ---------------- MAIN PAGE ----------------

st.markdown("<div class='main-title'>🧠 DocBot — PDF Assistant</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload your PDFs and ask questions in plain English</div>", unsafe_allow_html=True)

# ---------------- BEFORE LOAD ----------------
if st.session_state.vectorstore is None:
    st.info("👈 Upload PDFs from sidebar to get started")
    st.stop()

# ---------------- CHAT HISTORY ----------------
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg["content"])

# ---------------- USER INPUT ----------------
if prompt := st.chat_input("Ask anything about your uploaded PDFs..."):
    
    # Add user message to history
    st.session_state.chat_history.append(
        {"role": "user", "content": prompt}
    )

    # Display user message immediately
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)

    # ---------------- ASSISTANT RESPONSE ----------------
    with st.chat_message("assistant", avatar="🤖"):
        
        # Show loading spinner while LLM processes query
        with st.spinner("Thinking..."):
            try:
                answer = ask_question(
                    st.session_state.vectorstore,   # FAISS DB
                     prompt,                        # User query
                    st.session_state.chat_history   #Conversation context
                )

                st.markdown(answer)
                # Save assistant response in history
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception as e:
                st.error(f"Error: {e}")