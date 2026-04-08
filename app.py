import streamlit as st

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_classic.chains import RetrievalQA




st.set_page_config(
    page_title="IoBM University Q&A",
    page_icon="🎓",
    layout="centered"
)

st.title("IoBM Intelligent Question Answering System")
st.write("App started")

st.write(
    "Ask questions about **Institute of Business Management (IoBM)**. "
    "Answers are generated strictly from publicly available university website data."
)


st.sidebar.header("About")
st.sidebar.info(
    "This system uses Retrieval-Augmented Generation (RAG) to answer "
    "questions based on IoBM website content.\n\n"
    "• Embeddings: Sentence Transformers\n"
    "• Vector DB: FAISS\n"
    "• LLM: Ollama (Gemma 3 – 1B)\n"
)


def load_rag_pipeline():

    urls = [
        "https://www.iobm.edu.pk/",
        "https://www.iobm.edu.pk/campus-life",
        "https://www.iobm.edu.pk/facilities",
        "https://www.iobm.edu.pk/sports",
    ]

    # Load website data
    loader = WebBaseLoader(urls)
    documents = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Vector store
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # LLM via Ollama
    llm = Ollama(
        model="gemma3:1b",
        temperature=0
    )

    # RAG Chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True
    )

    return qa_chain


qa_chain = load_rag_pipeline()


query = st.text_input(
    "Ask a question about IoBM:",
    placeholder="e.g. Is there a gym facility at IoBM?"
)

if query:
    with st.spinner("Searching university data..."):
        result = qa_chain(query)

    st.subheader("Answer")
    st.write(result["result"])

    with st.expander("Sources"):
        for doc in result["source_documents"]:
            st.write(f"- {doc.metadata.get('source')}")
