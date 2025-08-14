# 🛡️ AnonyMedRAG – Privacy-Preserving Medical QA System


**AnonyMedRAG** is a privacy-aware Retrieval-Augmented Generation (RAG) system designed to extract meaningful insights from sensitive medical documents. It uses advanced NLP techniques and NER-based anonymization to protect personal health information (PHI) while allowing efficient question-answering using LLMs like LLaMA-3 via Hugging Face.

---

## Background

With the rise of large language models in healthcare and research, it's now possible to build intelligent systems that answer medical queries from documents like reports, prescriptions, or discharge summaries. However, these models often operate without sufficient privacy measures, risking exposure of Personally Identifiable Information (PII) and violating compliance standards like HIPAA.

---

## Problem Statement

- Medical documents contain **sensitive personal and health data**.
- Traditional RAG/LLM systems do not inherently **protect PII/PHI**.
- There is a need for a secure, flexible, and interactive pipeline that can handle multiple document types (PDF, DOCX, TXT, JSON), preserve privacy during inference, and still deliver meaningful and contextually relevant responses to end users.

---

## Proposed Solution

**AnonyMedRAG** offers an end-to-end solution with:

- **Multi-format document support** – Accepts PDFs, DOCX, JSON, TXT, and links.
- **Text chunking & embedding** – Uses `HuggingFace` Sentence Transformers and `FAISS` for efficient retrieval.
- **NER-based anonymization** – Automatically redacts sensitive entities (names, locations, dates, etc.) using spaCy.
- **Question-answering pipeline** – Uses `Meta-LLaMA` or other models through Hugging Face endpoints for contextual answers.
- **LLM orchestration** – Powered by LangChain's `RetrievalQA` chain for secure and accurate responses.
- **Streamlit UI** – Provides an intuitive web interface to upload, query, and explore responses interactively.

---

## Future Scope

- Extend anonymization with **custom medical NER models (e.g., Advanced NER Model, Fine-Tuned LLM on Medical dataset)**.
- Option to store & visualize extracted knowledge via knowledge graphs.
- Support for **fine-tuning or RAG-specific domain adaptation** using private data.

---

## Technologies Used

- Python · Streamlit · FAISS · Hugging Face Transformers · LangChain · spaCy · PyPDF2 · sentence-transformers · LLaMA-3



