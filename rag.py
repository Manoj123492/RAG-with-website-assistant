from uuid import uuid4
from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import unstructuredURLLoader
from langchain_text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface_embeddings import HuggingFaceEmbeddings



load_dotenv()

# variables 
CHUNK_SIZE = 1000
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
VECTORESTORE_DIR = Path(__file__).parent / "resources/vectorestore"
COLLECTION_NAME = "web_assistant"
llm = None
vector_store = None

def intitialize_components():
    global llm, vector_store
    
    if llm is None:
        llm = ChatGroq(
            model = "llama-3.3-70b-versatile",
            temperature=0.9,
            max_tokens=1000
        )
    if vector_store is None:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"trust_remote_code": True}
        )
        
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(VECTORESTORE_DIR)
        )
        
def process_urls(urls):
    yield "Initializing components..."
    
    
    intitialize_components()
    
    yield "Resetting vector store..."
    vector_store.reset_collection()
    
    yield "loading data from URLs..."
    loader = unstructuredURLLoader(urls=urls)
    
    documents = loader.load()
    
    yield "Splitting data into small chunks..."
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
    )
    
    docs = splitter.split_documents(documents)
    
    # attaching urls (sources to each doucment)
    for i, doc in enumerate(docs):
        doc.metadata["source"] = urls[i % len(urls)]
        
    yield "Adding docs chunks into ChromaDB..."
    ids = [str(uuid4()) for _ in range(len(docs))]
    vector_store.add_documents(documents=docs, ids=ids)
    
    yield "vector store successfully updated!"

def generate_answer(query):
    if not vector_store:
        raise RuntimeError("Vector store is not initialized. Please process URLs first.")
    
    retriever = vector_store.as_retriever()
        
    docs = retriever.invoke(query)
    
    content = "\n\n".join([doc.page_content for doc in docs])
    
    prompt = f"""
you are a helpful assistant.
answer the question only using content given below.
if the answer is not present, say "I don't know". don't hallucinate.

Content: {content}

Question: {query}
Answer:"""


    response = llm.invoke(prompt)
    
    sources = "\n".join(set([doc.metadata.get("source", "unknown") for doc in docs]))
    
    return response.content.strip(), sources


