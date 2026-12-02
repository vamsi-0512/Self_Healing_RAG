# 🚀 SELF-HEALING RAG

A production-style **Retrieval-Augmented Generation (RAG)** pipeline that retrieves relevant documentation from Anthropic's Claude Docs, evaluates answer quality, and automatically improves retrieval when necessary.

This project demonstrates the complete RAG workflow—from web scraping and vector database creation to semantic search and LLM-based answer generation.

---

## ✨ Features

* 🌐 Scrapes Anthropic documentation using **Playwright**
* 📄 Extracts clean webpage content
* ✂️ Splits documents into semantic chunks
* 🧠 Generates embeddings using **Sentence Transformers**
* 🗄️ Stores embeddings in **ChromaDB**
* 🔍 Retrieves relevant chunks through semantic similarity search
* 🤖 Generates grounded responses using **Groq Llama 3.3 70B**
* ✅ Includes a critic pipeline to evaluate answer quality
* 🔄 Supports iterative/self-healing retrieval pipeline

---

## 🏗️ Architecture

```
Anthropic Docs
        │
        ▼
 Playwright Scraper
        │
        ▼
 Clean Text Extraction
        │
        ▼
RecursiveCharacterTextSplitter
        │
        ▼
SentenceTransformer Embeddings
        │
        ▼
      ChromaDB
        │
        ▼
Semantic Retrieval
        │
        ▼
Groq Llama 3.3 70B
        │
        ▼
 Generated Answer
        │
        ▼
Critic Evaluation
        │
        ▼
 Improved Retrieval (Self-Healing)
```

---

## 🛠️ Tech Stack

* Python
* Playwright
* LangChain
* Sentence Transformers
* ChromaDB
* Groq API
* Llama 3.3 70B
* python-dotenv

---

## 📂 Project Structure

```
self-healing-rag/
│
├── ingest.py          # Scrapes docs and builds vector database
├── rag.py             # Retrieval + Generation pipeline
├── critic.py          # Evaluates generated answers
├── pipeline.py        # Complete self-healing workflow
├── chroma_db/         # Local vector database (ignored)
├── .env               # API keys (ignored)
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/<YOUR_USERNAME>/self-healing-rag.git
cd self-healing-rag
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install Playwright browser:

```bash
playwright install chromium
```

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

---

## ▶️ Usage

### Build the Knowledge Base

```bash
python ingest.py
```

This will:

* Scrape Anthropic documentation
* Split documents into chunks
* Generate embeddings
* Store vectors in ChromaDB

---

### Ask Questions

```bash
python rag.py
```

Example:

```
Question:
What is Claude?

Retrieved Sources:
- https://docs.anthropic.com/...

Answer:
Claude is Anthropic's family of AI models designed for reasoning,
coding, vision, and agentic workflows.
```

---

### Run the Complete Pipeline

```bash
python pipeline.py
```

The pipeline performs:

1. Retrieve relevant documents
2. Generate an answer
3. Critique answer quality
4. Improve retrieval if needed
5. Produce a refined response

---

## 📊 Example Questions

* What is Claude?
* What models does Anthropic offer?
* How does tool use work?
* What is prompt engineering?
* How do Claude agents work?

---

## 🎯 Learning Outcomes

This project demonstrates practical understanding of:

* Retrieval-Augmented Generation (RAG)
* Semantic Search
* Dense Vector Embeddings
* Vector Databases
* Prompt Engineering
* LLM Integration
* Playwright Web Scraping
* End-to-End AI Pipeline Development

---

## 🚀 Future Improvements

* Hybrid Search (BM25 + Vector Search)
* Cross-Encoder Re-ranking
* Multi-query Retrieval
* Streaming Responses
* Conversation Memory
* FastAPI Backend
* Streamlit Web Interface
* Docker Deployment
* Evaluation Metrics Dashboard

---

## 👨‍💻 Author

**Siri**

Built as a hands-on project to understand modern Retrieval-Augmented Generation systems and production AI workflows.
