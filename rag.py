import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

# Verify key loaded
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")
print(f"✅ Groq API key loaded: {api_key[:8]}...")

# Initialize Groq client
client = Groq(api_key=api_key)

# Load embedder + ChromaDB
embedder = SentenceTransformer("all-MiniLM-L6-v2")
db = chromadb.PersistentClient(path="./chroma_db")
collection = db.get_collection("anthropic_docs")

def retrieve(query, top_k=5):
    """Semantic search — find most relevant chunks"""
    query_embedding = embedder.encode([query])[0].tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    chunks = results["documents"][0]
    sources = [m["url"] for m in results["metadatas"][0]]
    return chunks, sources

def generate(query, chunks):
    """Generate answer using Groq + Llama3"""
    context = "\n\n---\n\n".join(chunks)

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": """You are an expert assistant for Anthropic Claude documentation.

Rules:
1. Answer ONLY from the supplied context.
2. Do NOT use outside knowledge.
3. If the answer is not completely supported by the context, reply:
"I don't have enough information in my knowledge base to answer this."
4. Answer in clear markdown.
5. Quote important terminology exactly as written in the documentation.
6. If useful, answer with bullet points."""
            },
            {
                "role": "user",
                "content": f"""Context:
{context}

Question: {query}

Answer based only on the context above:"""
            }
        ],
        temperature=0.1,  # Low temperature = more factual, less creative
        max_tokens=500
    )
    return response.choices[0].message.content

def rag_query(query):
    """Full RAG pipeline: retrieve → generate"""
    print(f"\n{'='*50}")
    print(f"📝 Query: {query}")
    print(f"{'='*50}")

    chunks, sources = retrieve(query)
    print(f"\n📚 Retrieved {len(chunks)} chunks from:")
    for s in set(sources):
        print(f"   - {s}")

    answer = generate(query, chunks)
    print(f"\n🤖 Answer:\n{answer}")

    return {
        "query": query,
        "answer": answer,
        "chunks": chunks,
        "sources": sources
    }

if __name__ == "__main__":
    test_questions = [
        "What is Claude?",
        "What models does Anthropic offer?",
        "How does tool use work in Claude?",
        "What is prompt engineering?",
        "How do Claude agents work?",
    ]

    for question in test_questions:
        rag_query(question)
        print()