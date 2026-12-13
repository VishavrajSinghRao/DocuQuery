import os
import sys
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ── Config ──────────────────────────────────────────────────────────────
DOCS_DIR = Path("./docs")
VECTORSTORE_DIR = "./vectorstore"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

LOADER_MAP: dict[str, type] = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
    ".docx": UnstructuredWordDocumentLoader,
}


def discover_documents() -> list[Path]:
    """Find all supported documents under ./docs."""
    if not DOCS_DIR.exists():
        print(f"[ERROR] Docs directory '{DOCS_DIR}' does not exist.")
        sys.exit(1)

    found: list[Path] = []
    for root, _dirs, files in os.walk(DOCS_DIR):
        for fname in files:
            fpath = Path(root) / fname
            if fpath.suffix.lower() in LOADER_MAP:
                found.append(fpath)
    return found


def load_document(file_path: Path):
    """Load a document and attach source filename metadata."""
    ext = file_path.suffix.lower()
    loader_cls = LOADER_MAP.get(ext)
    if loader_cls is None:
        return []

    try:
        loader = loader_cls(str(file_path))
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_file"] = file_path.name
        return docs
    except Exception as e:
        print(f"  [ERROR] Failed to load {file_path.name}: {e}")
        return []


def main():
    print("=" * 60)
    print("  Secure Mitra — RAG Database Builder")
    print("=" * 60)

    # 1. Discover documents
    files = discover_documents()
    if not files:
        print("[ERROR] No supported documents found in ./docs")
        sys.exit(1)

    print(f"\n[INFO] Found {len(files)} document(s):")
    for f in files:
        print(f"  - {f.name}")

    # 2. Load all documents
    print("\n[INFO] Loading documents...")
    all_docs = []
    for f in files:
        docs = load_document(f)
        all_docs.extend(docs)
        print(f"  [OK] Loaded {len(docs)} page(s)/section(s) from {f.name}")

    if not all_docs:
        print("[ERROR] No content could be loaded from documents.")
        sys.exit(1)

    # 3. Chunk documents
    print(f"\n[INFO] Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(all_docs)
    print(f"[INFO] Created {len(chunks)} chunks.")

    # 4. Create embeddings and store in ChromaDB
    print("\n[INFO] Generating embeddings and saving to ChromaDB...")
    embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

    if os.path.exists(VECTORSTORE_DIR):
        shutil.rmtree(VECTORSTORE_DIR)
        print("[INFO] Cleared old vectorstore.")

    Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=VECTORSTORE_DIR,
    )

    print(f"\n[SUCCESS] Vectorstore created at '{VECTORSTORE_DIR}' with {len(chunks)} vectors.")
    print("=" * 60)
    print("  Done! Run 'python main.py' to start the application.")
    print("=" * 60)


if __name__ == "__main__":
    main()
