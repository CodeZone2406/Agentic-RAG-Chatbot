# PDF RAG Assistant

A Streamlit app for asking questions about uploaded PDF documents. It extracts PDF text, splits it into overlapping chunks, embeds the chunks with OpenAI, and retrieves relevant passages from an in-memory vector store. Users can search across all uploaded PDFs or select a specific document. Answers are generated with Groq and streamed to the chat, with source and page references included in the retrieved context.

## Features

- Upload one or more PDF files.
- Choose whether to search all uploaded PDFs or a specific PDF.
- Retrieve the three most relevant text chunks for each query.
- Stream generated answers in the chat interface.
- Keep chat history during the active Streamlit session.

## Requirements

- Python
- OpenAI API key for document embeddings
- Groq API key for answer generation

## Setup

1. Clone the repository and open its root directory.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the repository root:

   ```dotenv
   OPENAI_API_KEY=your_openai_api_key
   GROQ_API_KEY=your_groq_api_key
   ```

   Keep this file private; do not commit API keys.

## Run

From the repository root, start the app with:

```bash
streamlit run apps/5_rag_agent.py
```

Upload PDF files in the browser, wait for processing to finish, choose a document scope, and enter a question.

## How it works

PDFs are loaded and split into chunks of 1,000 characters with 200 characters of overlap. OpenAI's `text-embedding-3-large` model creates embeddings, which are stored in an in-memory vector store. For each query, the app retrieves up to three similar chunks and sends them with the chat history to Groq's `openai/gpt-oss-120b` model. The answer is streamed to the UI.

## Limitations

- Uploaded PDFs, embeddings, and chat history are held in memory for the active app session and are not persisted across server restarts.
- PDFs must contain extractable text; scanned documents may require OCR before they can be searched.
- Answers are grounded in retrieved passages, but generated responses can still be inaccurate. Verify important claims against the cited PDF pages.
