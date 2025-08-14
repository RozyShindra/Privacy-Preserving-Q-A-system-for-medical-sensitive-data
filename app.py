import streamlit as st
from process_input import process_input
from rag_system import answer_question

def main():
    st.title("Privacy-Preserving RAG for Medical Q&A")

    input_type = st.selectbox("Choose Input Type", ["Link", "PDF", "Text", "DOCX", "TXT", "JSON"])
    
    input_data = None
    if input_type == "Link":
        number_input = st.number_input("Enter number of links", min_value=1, max_value=20, step=1)
        input_data = [st.text_input(f"URL {i+1}") for i in range(number_input)]
    elif input_type == "Text":
        input_data = st.text_area("Paste your text here")
    else:
        input_data = st.file_uploader(f"Upload your {input_type} file", type=input_type.lower())

    if st.button("Process"):
        if input_data:
            vectorstore = process_input(input_type, input_data)
            st.session_state["vectorstore"] = vectorstore
            st.success("Document processed and indexed.")
    
    if "vectorstore" in st.session_state:
        query = st.text_input("Ask your medical question:")
        if st.button("Get Answer"):
            answer = answer_question(st.session_state["vectorstore"], query)
            st.markdown(f"**Answer:** {answer['result']}")

if __name__ == "__main__":
    main()
