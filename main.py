
import os
import streamlit as st
from llama_index.core import Settings
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.embeddings.nvidia import NVIDIAEmbedding
from llama_index.llms.nvidia import NVIDIA

from document_processors import load_multimodal_data, load_data_from_directory
from utils import set_environment_variables

# Set up the page configuration
st.set_page_config(layout="wide")

# Initialize settings
def initialize_settings():
    Settings.embed_model = NVIDIAEmbedding(model="nvidia/nv-embedqa-e5-v5", truncate="END")
    Settings.llm = NVIDIA(model="meta/llama-3.1-70b-instruct")
    Settings.text_splitter = SentenceSplitter(chunk_size=600)

# Create index from documents
def create_index(documents):
    vector_store = MilvusVectorStore(
            host = "127.0.0.1",
            port = 19530,
            dim = 1024
    )
    # vector_store = MilvusVectorStore(uri="./milvus_demo.db", dim=1024, overwrite=True) #For CPU only vector store
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_documents(documents, storage_context=storage_context)


# Main function to run the Streamlit app

def main():
    set_environment_variables()
    initialize_settings()

    # Add custom CSS to make left column fixed
    st.markdown("""
    <style>
    .main .block-container {
        padding-top: 1rem;
        padding-right: 1rem;
        padding-left: 1rem;
        padding-bottom: 1rem;
        max-width: 1200px; /* Adjust as needed */
    }
    
    /* Target the first column (left side) */
    section[data-testid="column"]:first-child {
        position: sticky !important;
        top: 0 !important;
        height: 100vh !important;
        overflow-y: auto !important;
        z-index: 10 !important;
        background-color: rgba(255, 255, 255, 0.95) !important;
        backdrop-filter: blur(10px) !important;
    }
    
    /* Dark mode support */
    [data-testid="column"]:first-child:has(section[data-testid="column"]) {
        background-color: rgba(47, 47, 49, 0.95) !important;
    }
    
    /* Ensure right column scrolls independently */
    section[data-testid="column"]:nth-child(2) {
        overflow-y: auto !important;
        height: 100vh !important;
    }
    
    /* Fix chat input positioning */
    .stChatInputContainer {
        position: fixed !important;
        bottom: 20px;
        right: 20px;
        width: 70% !important;
        z-index: 100 !important;
    }
    </style>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 2])

    # ---------- LEFT SIDE (now sticky/fixed) ----------
    with col1:
        st.image("logo.jpeg", width=150)
        st.title("Multimodal RAG")

        input_method = st.radio("Choose input method:", ("Upload Files", "Enter Directory Path"))

        if input_method == "Upload Files":
            uploaded_files = st.file_uploader("Drag and drop files here", accept_multiple_files=True)

            if uploaded_files and st.button("Process Files"):
                with st.spinner("Processing files..."):
                    documents = load_multimodal_data(uploaded_files)
                    st.session_state['index'] = create_index(documents)
                    st.session_state['history'] = []
                st.success("Files processed and index created!")

        else:
            directory_path = st.text_input("Enter directory path:")

            if directory_path and st.button("Process Directory"):
                if os.path.isdir(directory_path):
                    with st.spinner("Processing directory..."):
                        documents = load_data_from_directory(directory_path)
                        st.session_state['index'] = create_index(documents)
                        st.session_state['history'] = []
                    st.success("Directory processed and index created!")
                else:
                    st.error("Invalid directory path. Please enter a valid path.")

    # ---------- RIGHT SIDE (scrollable chat area) ----------
    with col2:
        if 'index' in st.session_state:

            # Center-align title
            st.markdown(
                "<h1 style='text-align: center;'>Chat</h1>",
                unsafe_allow_html=True
            )

            if 'history' not in st.session_state:
                st.session_state['history'] = []

            query_engine = st.session_state['index'].as_query_engine(
                similarity_top_k=20,
                streaming=True
            )

            # CHAT HISTORY
            chat_container = st.container()
            with chat_container:
                for message in st.session_state['history']:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])

            user_input = st.chat_input("Enter your query:")

            if user_input:
                with st.chat_message("user"):
                    st.markdown(user_input)

                st.session_state['history'].append(
                    {"role": "user", "content": user_input}
                )

                with st.chat_message("assistant"):
                    message_placeholder = st.empty()
                    full_response = ""
                    response = query_engine.query(user_input)

                    for token in response.response_gen:
                        full_response += token
                        message_placeholder.markdown(full_response + "▌")

                    message_placeholder.markdown(full_response)

                st.session_state['history'].append(
                    {"role": "assistant", "content": full_response}
                )

            if st.button("Clear Chat"):
                st.session_state['history'] = []
                st.rerun()

if __name__ == "__main__":
    main()
