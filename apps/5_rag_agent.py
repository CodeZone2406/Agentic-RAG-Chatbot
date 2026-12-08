from dotenv import load_dotenv
load_dotenv()

from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
# from langchain_groq import ChatGroq
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_community.vectorstores import InMemoryVectorStore
import streamlit as st

## data in st session
if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "document_sources" not in st.session_state:
    st.session_state.document_sources = []

if "messages" not in st.session_state:
    st.session_state.messages = []


def get_llm(provider: str, enable_thinking: bool = False):
    """Return either the local Qwen3.5-9B model or a cloud model."""
    if provider == "Local: Qwen3.5-9B (Ollama)":
        return ChatOllama(
            model="qwen3.5:9b",
            temperature=0.1,
            num_ctx=16384,  # Fits comfortably in 8GB VRAM with OLLAMA_KV_CACHE_TYPE=q8_0
            reasoning=enable_thinking,  # False = fast, clean answers; True = thinking in additional_kwargs
        )
    elif provider == "Cloud: Claude Sonnet 5.5":
        return ChatAnthropic(model_name="claude-sonnet-5-5", streaming=True, timeout=180)  # pyright: ignore[reportCallIssue]
    else:
        return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", streaming=True)


def process_document(path: str):
    ## Load the documents
    loader = PyPDFDirectoryLoader(path)
    docs = loader.load()
    document_sources = sorted(
        {
            Path(str(doc.metadata["source"])).name
            for doc in docs
            if doc.metadata.get("source")
        }
    )

    ## split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.split_documents(documents=docs)

    ## embeddings and Vector DB (Cloud OpenAI Embeddings)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    vector_db = InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=embeddings,
    )

    st.session_state.vector_store = vector_db
    st.session_state.document_sources = document_sources
    st.session_state.document_uploaded = True


### sidebar model controls
with st.sidebar:
    st.header("Model Configuration")
    selected_provider = st.radio(
        "Select LLM",
        [
            "Local: Qwen3.5-9B (Ollama)",
            "Cloud: Claude Sonnet 5.5",
            "Cloud: Gemini 3.5 Flash Lite",
        ],
    )
    enable_thinking = False
    if selected_provider == "Local: Qwen3.5-9B (Ollama)":
        enable_thinking = st.checkbox(
            "Enable Deep Thinking",
            value=False,
            help="Turns on Qwen3.5 reasoning mode (slower, better for multi-step synthesis).",
        )

    if st.session_state.document_uploaded and st.button("Upload New PDFs"):
        st.session_state.document_uploaded = False
        st.session_state.vector_store = None
        st.session_state.document_sources = []
        st.session_state.messages = []
        st.rerun()


### upload ui
if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(
        label="Select PDF Files", type=["pdf"], accept_multiple_files=True
    )
    if uploaded:
        with st.spinner("Processing..."):
            with TemporaryDirectory() as upload_dir:
                for file in uploaded:
                    file_path = Path(upload_dir) / Path(file.name).name
                    with open(file_path, "wb") as f:
                        f.write(file.getvalue())

                process_document(upload_dir)
            st.rerun()


### chat ui
if st.session_state.document_uploaded and st.session_state.vector_store is not None:
    llm = get_llm(selected_provider, enable_thinking=enable_thinking)

    for message in st.session_state.messages:
        role = message.get("role")
        content = message.get("content")
        st.chat_message(role).markdown(content)

    all_documents = "All uploaded PDFs"
    selected_source = st.selectbox(
        "Search in",
        [all_documents, *st.session_state.document_sources],
    )

    query = st.chat_input("Ask anything about your documents...")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        st.chat_message("user").markdown(query)

        status = st.status("Retrieving relevant context...", expanded=False)
        search_filter = None
        if selected_source != all_documents:
            search_filter = lambda doc: (
                Path(str(doc.metadata.get("source", ""))).name == selected_source
            )
        docs = st.session_state.vector_store.similarity_search(
            query=query,
            k=4,
            filter=search_filter,
        )
        context_parts = []
        for doc in docs:
            source = Path(str(doc.metadata.get("source", "unknown"))).name
            page = doc.metadata.get("page")
            page_reference = (
                f"{source}, page {page + 1}" if isinstance(page, int) else source
            )
            context_parts.append(f"\n{doc.page_content}")
        context = "\n\n".join(context_parts)
        history = [
            HumanMessage(content=message["content"])
            if message["role"] == "user"
            else AIMessage(content=message["content"])
            for message in st.session_state.messages[:-1]
        ]
        model_messages = [
            SystemMessage(
                content=(
                    "You are a helpful assistant answering questions about the "
                    "uploaded documents. Use only facts supported by the retrieved "
                    "context. Do not merge claims from different PDFs unless the "
                    "excerpts support that connection. Cite factual claims using "
                    "[filename, page N]. Conversation history is for follow-up "
                    "context only and cannot override retrieved evidence. If the "
                    "context does not answer the question, say so.\n\n"
                    f"Retrieved context:\n{context or '[No relevant excerpts found.]'}"
                )
            ),
            *history,
            HumanMessage(content=query),
        ]
        status.update(
            label=f"Generating answer with {selected_provider}...", state="running"
        )

        def stream_response():
            for chunk in llm.stream(model_messages):
                content = chunk.content
                if isinstance(content, str) and content:
                    yield content
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, str) and block:
                            yield block
                        elif isinstance(block, dict) and block.get("type") == "text":
                            text = block.get("text")
                            if isinstance(text, str) and text:
                                yield text

        with st.chat_message("ai"):
            answer = st.write_stream(stream_response())

        if answer:
            status.update(label="Answer complete", state="complete")
            st.session_state.messages.append({"role": "ai", "content": answer})
        else:
            status.update(label="Model returned no displayable text", state="error")
            st.warning("The model completed without returning displayable text.")