import streamlit as st
import tempfile
from rag_pipeline import load_pdf, split_documents, create_vector_store, answer_question

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📄")
st.title("📄 Document Q&A Assistant")
st.caption("Upload one or more PDFs and ask questions — answers are grounded only in your documents.")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

uploaded_files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)

if uploaded_files:
    new_files = [f for f in uploaded_files if f.name not in st.session_state.indexed_files]

    if new_files:
        with st.spinner(f"Indexing {len(new_files)} new document(s)..."):
            all_chunks = []
            for uploaded_file in new_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                pages = load_pdf(tmp_path)
                chunks = split_documents(pages)

                for chunk in chunks:
                    chunk.metadata["source_file"] = uploaded_file.name

                all_chunks.extend(chunks)
                st.session_state.indexed_files.append(uploaded_file.name)

            if st.session_state.vectorstore is None:
                st.session_state.vectorstore = create_vector_store(all_chunks, persist_directory=None)
            else:
                st.session_state.vectorstore.add_documents(all_chunks)

        st.success(f"Indexed: {', '.join([f.name for f in new_files])}")

if st.session_state.indexed_files:
    st.caption(f"📚 Currently indexed: {', '.join(st.session_state.indexed_files)}")

if st.session_state.vectorstore is not None:
    for q, a, srcs in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.write(a)
            st.caption(f"Sources: {srcs}")

    question = st.chat_input("Ask a question about your documents...")

    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources, standalone_q = answer_question(
                    st.session_state.vectorstore, 
                    question, 
                    chat_history=st.session_state.chat_history
                )
                results = st.session_state.vectorstore.similarity_search(standalone_q, k=4)
                source_strs = []
                for r in results:
                    fname = r.metadata.get("source_file", "document")
                    page = r.metadata.get("page_label", "?")
                    source_strs.append(f"{fname} (p.{page})")
                unique_sources = ", ".join(sorted(set(source_strs)))

            st.write(answer)
            with st.expander("🔍 How this was retrieved"):
                st.write(f"Standalone question used for search: *{standalone_q}*")
            st.caption(f"Sources: {unique_sources}")

        st.session_state.chat_history.append((question, answer, unique_sources))
else:
    st.info("Upload one or more PDFs above to get started.")