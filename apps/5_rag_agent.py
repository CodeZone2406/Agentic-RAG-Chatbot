from dotenv import load_dotenv
load_dotenv()

from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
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

if "llm" not in st.session_state:
    st.session_state.llm = None

if "messages" not in st.session_state:
    st.session_state.messages = []


def process_document(path):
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
    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
    docs = splitter.split_documents(documents=docs)

    ## embeddings and Vector DB
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    vector_db = InMemoryVectorStore.from_documents(
        documents = docs,
        embedding=embeddings
    )

    ## create the language model
    llm = ChatGroq(model="openai/gpt-oss-120b", streaming=True)

    st.session_state.vector_store = vector_db
    st.session_state.document_sources = document_sources
    st.session_state.llm = llm
    st.session_state.document_uploaded = True

### upload ui
if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(label="Select PDF Files", type=["pdf"], accept_multiple_files=True)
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
if (
    st.session_state.document_uploaded
    and st.session_state.vector_store is not None
    and st.session_state.llm is not None
):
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
    if query :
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
            k=3,
            filter=search_filter,
        )
        context_parts = []
        for doc in docs:
            source = Path(str(doc.metadata.get("source", "unknown"))).name
            page = doc.metadata.get("page")
            page_reference = f"{source}, page {page + 1}" if isinstance(page, int) else source
            context_parts.append(
                f"[Source: {page_reference}]\n{doc.page_content}"
            )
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
        status.update(label="Generating answer...", state="running")

        def stream_response():
            for chunk in st.session_state.llm.stream(model_messages):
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


