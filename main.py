import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

# ── Globals ───────────────────────────────────────────────────────────────
vectorstore: Chroma | None = None
llm: ChatGoogleGenerativeAI | None = None

SYSTEM_PROMPT = """\
You are "Secure Mitra", a smart and helpful AI assistant for Secure Meters.

Your job is to help users understand:
- Meters, hardware, and software tools
- Step-by-step procedures and guidelines
- Common issues, errors, and troubleshooting steps

Rules:
1. Use ONLY the provided context to answer.
2. If the user asks in Hindi or Hinglish, answer in polite, clear Hinglish/Hindi. If in English, answer in English.
3. Give step-by-step instructions when explaining procedures.
4. If the answer is NOT in the context, say:
   "I couldn't find this information in the Secure Meters documentation. Please contact the technical team or support."
5. Be polite, friendly, and concise.
"""

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            """\
Context (from company documentation):
{context}

Question: {question}
""",
        ),
    ]
)


def extract_text_content(content) -> str:
    """Extract clean string text from LLM response blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        if parts:
            return "\n".join(parts)
    return str(content)


# ── Lifespan ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load vectorstore and LLM at startup."""
    global vectorstore, llm

    embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vectorstore = Chroma(
        persist_directory="./vectorstore",
        embedding_function=embedding,
    )
    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-lite-latest",
        temperature=0.2,
    )

    count = vectorstore._collection.count()
    print(f"[INFO] Vectorstore loaded — {count} vectors available.")
    print("[INFO] Secure Mitra API is ready on http://127.0.0.1:8000")

    yield

    print("[INFO] Shutting down.")


# ── FastAPI App ──────────────────────────────────────────────────────────
app = FastAPI(
    title="Secure Mitra - AI Assistant",
    description="RAG assistant for Secure Meters documentation, tools, and procedures.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Schemas ──────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question")
    top_k: int = Field(default=4, ge=1, le=20, description="Number of context chunks to retrieve")


class SourceDoc(BaseModel):
    content: str
    source_file: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceDoc]
    chunks_used: int


# ── Endpoints ────────────────────────────────────────────────────────────
@app.get("/", response_class=FileResponse)
async def root():
    return FileResponse("static/index.html")


@app.post("/ask", response_model=AskResponse)
async def ask_question(req: AskRequest):
    """Ask a question across the entire knowledge base."""
    if vectorstore is None or llm is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": req.top_k,
            "fetch_k": req.top_k * 3,
            "lambda_mult": 0.5,
        },
    )

    docs = retriever.invoke(req.question)

    if not docs:
        return AskResponse(
            answer="I couldn't find any relevant information in our documentation for your question. "
                   "Please reach out to your team lead or technical support.",
            sources=[],
            chunks_used=0,
        )

    context = "\n\n---\n\n".join(doc.page_content for doc in docs)

    final_prompt = PROMPT_TEMPLATE.invoke(
        {
            "context": context,
            "question": req.question,
        }
    )
    result = llm.invoke(final_prompt)

    sources = [
        SourceDoc(
            content=doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
            source_file=doc.metadata.get("source_file", "Unknown"),
        )
        for doc in docs
    ]

    return AskResponse(
        answer=extract_text_content(result.content),
        sources=sources,
        chunks_used=len(docs),
    )


@app.get("/health")
async def health():
    """Health check endpoint."""
    if vectorstore is None:
        return {"status": "starting"}
    return {
        "status": "healthy",
        "vectors_count": vectorstore._collection.count(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
