from langchain.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEndpoint
from anonymization import redact_sensitive_info
from secret_api_keys import huggingface_api_key

def answer_question(vectorstore, query):
    """Answers a question based on the provided vectorstore with anonymization."""
    llm = HuggingFaceEndpoint(
        repo_id='meta-llama/Meta-Llama-3-8B-Instruct',
        token=huggingface_api_key,
        temperature=0.6
    )
    
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())

    # Step 1: Anonymize query
    redacted_query = redact_sensitive_info(query)

    # Step 2: Get answer from RAG model
    answer = qa({"query": redacted_query})["result"]

    # Step 3: Anonymize model's response
    redacted_answer = redact_sensitive_info(answer)

    return redacted_answer

