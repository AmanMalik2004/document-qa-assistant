# 📄 Document Q&A Assistant (RAG)

A Retrieval-Augmented Generation (RAG) app that lets you upload PDFs and ask questions in natural language — answers are grounded strictly in your documents, not the LLM's general knowledge.

## Features
- Upload one or multiple PDFs
- Semantic search over document content (not just keyword matching)
- Answers cite the exact source file and page number
- Conversational follow-up questions (e.g. "what about for postpaid?" correctly resolves using prior context)
- Refuses to answer if the information isn't in the document (no hallucination)

## How it works
1. PDF is split into overlapping text chunks
2. Chunks are converted to embeddings using `all-MiniLM-L6-v2` (Sentence-Transformers, runs locally — no API cost)
3. Embeddings are stored in a ChromaDB vector store
4. On each question, the query is embedded and matched against stored chunks via similarity search
5. Follow-up questions are rewritten into standalone questions using chat history before retrieval
6. Retrieved chunks + question are passed to Llama 3.3 70B (via Groq API) to generate a grounded answer

## Tech Stack
- **Orchestration:** LangChain
- **Embeddings:** Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Vector DB:** ChromaDB
- **LLM:** Llama 3.3 70B via Groq API
- **UI:** Streamlit

## Running locally
\`\`\`bash
pip install -r requirements.txt
# Add your Groq API key to a .env file: GROQ_API_KEY=your_key_here
streamlit run app.py
\`\`\`

## Future improvements
- Support for non-PDF formats (docx, txt)
- Persistent storage across sessions
- Fine-tuned domain-specific embeddings

