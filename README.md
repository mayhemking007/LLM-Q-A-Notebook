# LLM Document Question-Answer Notebook

A Jupyter Notebook that answers natural-language queries using text from documents.  
This notebook ingests PDF(s), builds embeddings, stores them in Pinecone, and uses an OpenAI chat model (via LangChain) to answer questions by retrieving relevant document chunks.

---

## Table of contents
1. About  
2. Key features  
3. Required imports  
4. Environment variables & API keys  
5. Notebook structure  
6. Example usage  
7. Implementation notes & tuning tips  
8. Troubleshooting  
9. Security & privacy  
10. License  

---

## 1. About
This repository contains a single Jupyter Notebook (`test.ipynb`) that demonstrates how to build a retrieval-augmented question answering (RAG) pipeline:

- Load PDFs (from a directory)  
- Split long text into chunks  
- Compute embeddings using OpenAI embeddings  
- Store embeddings in Pinecone vector store  
- Retrieve relevant chunks for a question  
- Use an OpenAI chat model via LangChain to generate answers  

---

## 2. Key features
- **PDF directory loader** — process multiple files at once  
- **Smart text splitting** — maintains context using `RecursiveCharacterTextSplitter`  
- **OpenAI embeddings + Chat model** — semantic search + natural responses  
- **Pinecone vector store** — scalable similarity search  
- **Notebook format** — run step-by-step and experiment easily  

---

## 3. Required imports
These are the main imports used in the notebook:

```python
import os
import openai
import langchain
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_pinecone import PineconeVectorStore 
from langchain.chains.question_answering import load_qa_chain

```

## 4. Environment variables & API keys

```bash
export OPENAI_API_KEY="sk-..."
export PINECONE_API_KEY="your-pinecone-key"
export PINECONE_ENV="us-west1-aws"   # Pinecone environment/region
```

## 5. Example usage
```python
loader = PyPDFDirectoryLoader("./data/pdfs")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(docs)

```
Initialize embeddings & model
```python
embeddings = OpenAIEmbeddings()
chat_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)

```

Pinecone vector store
```python
pinecone_client = Pinecone(api_key=os.environ["PINECONE_API_KEY"], environment=os.environ["PINECONE_ENV"])
index_name = "document-qa"
vector_store = PineconeVectorStore(pinecone_client, index_name=index_name, embedding=embeddings)

```

Retrieve & answer
```python
query = "How do I reset the device to factory settings?"
results = vector_store.similarity_search(query, k=5)

qa_chain = load_qa_chain(chat_llm, chain_type="stuff")
answer = qa_chain.run(input_documents=results, question=query)

print(answer)

```

## 6. Implementation notes & tuning tips

- **Chunk size & overlap:** 800–1200 size with 150–300 overlap works well

- **Top-k retrieval:** try k=3–7 depending on document length

- **Temperature:** 0.0–0.2 for factual answers, higher for creative outputs

- **Metadata:** include source, page, chunk_id for provenance

- **Cost control:** embed once and reuse the Pinecone index



## 7. Security & privacy
- Never commit API keys

- Don’t send sensitive documents to OpenAI without approval

- Use namespaces/indexes for separation in Pinecone
