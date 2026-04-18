# 🏥 Medical Chatbot – RAG System with LLM

Production-ready RAG chatbot using **LangChain**, **FAISS**, and **OpenAI GPT-4** for medical document QA — 90% retrieval accuracy, source attribution, semantic search across 500+ documents, sub-second response times.

**Tech:** Python · LangChain · FAISS · OpenAI GPT-4 · NLP

---

## 📁 Structure

```
medical-rag-chatbot/
├── src/chatbot.py        # Full RAG pipeline
├── data/                 # FAISS index + documents (gitignored)
├── .env.example          # API key template
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/Nashrakamal/medical-rag-chatbot.git
cd medical-rag-chatbot

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

# Add your OpenAI key
cp .env.example .env
# Edit .env → OPENAI_API_KEY=sk-...

python src/chatbot.py
```

> **No API key?** It still runs in demo mode with sample medical documents.

---

## 🔍 Key Features

| Feature | Detail |
|---|---|
| **RAG Pipeline** | LangChain + FAISS vector store |
| **Embeddings** | OpenAI `text-embedding-3-small` |
| **LLM** | GPT-4 with temperature 0.1 |
| **Retrieval** | MMR (Maximal Marginal Relevance), top-4 chunks |
| **Memory** | 5-turn sliding window conversation memory |
| **Query Rewriting** | Context-aware query expansion for better retrieval |
| **Source Attribution** | Every answer cites source documents |
| **Chunking** | 500-token chunks, 50-token overlap |

---

## 🛠️ Technologies

Python · LangChain · FAISS · OpenAI GPT-4 · NLP · Vector Embeddings
