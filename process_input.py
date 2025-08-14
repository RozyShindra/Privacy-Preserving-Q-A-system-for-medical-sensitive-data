import os
import json
import numpy as np
import faiss
from io import BytesIO
from docx import Document
from PyPDF2 import PdfReader
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore

def process_input(input_type, input_data):
    """Processes different input types and returns a vectorstore."""
    if input_type == "Link":
        loader = WebBaseLoader(input_data)
        documents = loader.load()
        texts = [doc.page_content for doc in CharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(documents)]
    elif input_type in {"PDF", "DOCX", "TXT", "JSON"}:
        if input_type == "PDF":
            text = "".join([page.extract_text() for page in PdfReader(BytesIO(input_data.read())).pages])
        elif input_type == "DOCX":
            doc = Document(BytesIO(input_data.read()))
            text = "\n".join([para.text for para in doc.paragraphs])
        elif input_type == "TXT":
            text = input_data.read().decode('utf-8')
        elif input_type == "JSON":
            text = json.dumps(json.load(input_data), indent=4)
        texts = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_text(text)
    elif input_type == "Text":
        texts = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_text(input_data)
    else:
        raise ValueError("Unsupported input type")

    model_name = "sentence-transformers/all-mpnet-base-v2"
    embedding_model = HuggingFaceEmbeddings(model_name=model_name, model_kwargs={'device': 'cpu'})

    sample_embedding = np.array(embedding_model.embed_query("sample"))
    index = faiss.IndexFlatL2(sample_embedding.shape[0])

    vector_store = FAISS(
        embedding_function=embedding_model.embed_query,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
    )
    vector_store.add_texts(texts)
    return vector_store
