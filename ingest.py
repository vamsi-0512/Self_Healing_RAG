import asyncio
from playwright.async_api import async_playwright
from langchain.text_splitter import RecursiveCharacterTextSplitter
import chromadb
from sentence_transformers import SentenceTransformer

DOCS_URLS = [
    "https://docs.anthropic.com/en/docs/intro-to-claude",
    "https://docs.anthropic.com/en/docs/about-claude/models/overview",
    "https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview",
    "https://docs.anthropic.com/en/docs/build-with-claude/tool-use/overview",
    "https://docs.anthropic.com/en/docs/build-with-claude/agents",
]

async def scrape_page(browser, url):
    try:
        page = await browser.new_page()
        await page.goto(url, wait_until="networkidle", timeout=30000)

        # Wait for main content to load
        await page.wait_for_selector("main, article, .content", timeout=10000)

        # Extract only the text content
        text = await page.evaluate("""() => {
            // Remove nav, footer, sidebar
            ['nav', 'footer', 'header', 'aside', '.sidebar'].forEach(sel => {
                document.querySelectorAll(sel).forEach(el => el.remove());
            });
            const main = document.querySelector('main') || 
                         document.querySelector('article') || 
                         document.body;
            return main.innerText;
        }""")

        await page.close()
        print(f"✅ Scraped: {url} ({len(text)} chars)")
        return {"url": url, "content": text}

    except Exception as e:
        print(f"❌ Failed: {url} — {e}")
        return None

async def scrape_all():
    docs = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        for url in DOCS_URLS:
            doc = await scrape_page(browser, url)
            if doc:
                docs.append(doc)
        await browser.close()
    return docs

def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = []
    for doc in docs:
        if not doc:
            continue
        splits = splitter.split_text(doc["content"])
        for i, split in enumerate(splits):
            chunks.append({
                "text": split,
                "url": doc["url"],
                "chunk_id": f"chunk_{len(chunks)}_{i}"
            })
    print(f"Total chunks: {len(chunks)}")
    return chunks

def store_in_chromadb(chunks):
    client = chromadb.PersistentClient(path="./chroma_db")

    try:
        client.delete_collection("anthropic_docs")
        print("Cleared existing collection")
    except:
        pass

    collection = client.create_collection("anthropic_docs")

    print("Generating embeddings (this takes ~1 min)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    # Store in batches of 100
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        collection.add(
            documents=[c["text"] for c in batch],
            embeddings=embeddings[i:i+batch_size].tolist(),
            ids=[c["chunk_id"] for c in batch],
            metadatas=[{"url": c["url"]} for c in batch]
        )
        print(f"Stored batch {i//batch_size + 1}")

    print(f"\n✅ Stored {len(chunks)} chunks in ChromaDB")
    return collection

def main():
    print("=" * 50)
    print("Step 1: Scraping Anthropic docs with Playwright")
    print("=" * 50)
    docs = asyncio.run(scrape_all())
    print(f"Successfully scraped {len(docs)} pages\n")

    print("=" * 50)
    print("Step 2: Chunking documents")
    print("=" * 50)
    chunks = chunk_documents(docs)
    print()

    print("=" * 50)
    print("Step 3: Storing in ChromaDB")
    print("=" * 50)
    store_in_chromadb(chunks)

    print("\n🎉 Knowledge base ready! Run rag.py next.")

if __name__ == "__main__":
    main()