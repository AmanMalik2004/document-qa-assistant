import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    return pages

def split_documents(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(pages)
    return chunks

def create_vector_store(chunks, persist_directory="chroma_db"):
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    return vectorstore

PROMPT_TEMPLATE = """You are a helpful assistant answering questions based ONLY on the context below.
If the answer is not contained within the context, say "I couldn't find the answer in the document."-- do not make up an answer.

Context:
{context}

Question: {question}
Answer:
"""

def answer_question(vectorstore, question, chat_history=None, k=4):
    standalone_question = condense_question(chat_history or [], question)

    results = vectorstore.similarity_search(standalone_question, k=k)
    context = "\n\n---\n\n".join([r.page_content for r in results])

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    formatted_prompt = prompt.format(context=context, question=standalone_question)

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )
    response = llm.invoke(formatted_prompt)

    sources = [r.metadata.get("page_label") for r in results]
    return response.content, sources, standalone_question

CONDENSE_PROMPT = """Given the conversation history and a follow-up question, rewrite the follow-up 
question to be a standalone question that includes all necessary context.
If the follow-up question is already standalone, return it unchanged.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Question:"""

def condense_question(chat_history, question):
    if not chat_history:
        return question
    
    history_text = "\n".join([f"Q: {q}\nA: {a}" for q, a, _ in chat_history[-3:]])

    prompt = ChatPromptTemplate.from_template(CONDENSE_PROMPT)
    formatted_prompt = prompt.format(chat_history=history_text, question=question)

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )
    response = llm.invoke(formatted_prompt)

    return response.content.strip()

if __name__ == "__main__":
    pages = load_pdf("telecom_guide.pdf")
    chunks = split_documents(pages)
    print(f"Loaded {len(pages)} pages, split into {len(chunks)} chunks.")
    # print(f"First chunk preview: {chunks[0].page_content[:300]}")
    # print(f"Metadata (show page number): {chunks[0].metadata}")

    vectorstore = create_vector_store(chunks, persist_directory=None)
    # print("Vector store created and saved to './chroma_db'")

    # results = vectorstore.similarity_search("What is the purpose of this document?", k=3)
    # print(f"\nTop {len(results)} results for the query 'What is the purpose of this document?':\n")
    # for i, r in enumerate(results):
    #     print(f"Result {i+1} (page {r.metadata.get('page_label')})---")
    #     print(r.page_content[:200])
    #     print()

    question = "What is the fair use policy for data plans?"
    answer, sources, standalone_question = answer_question(vectorstore, question)

    print(f"Question: {question}\n")
    print(f"Answer: {answer}\n")
    print(f"Sources: pages {sources}")