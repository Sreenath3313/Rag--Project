from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb


# ============================================================
# STEP 1 — FIND ALL PDF DOCUMENTS
# ============================================================

documents_path = Path("documents")

pdf_files = list(
    documents_path.glob("*.pdf")
)

print("\nPDF files found:")

for pdf_file in pdf_files:
    print("-", pdf_file.name)

print(
    "\nTotal PDFs:",
    len(pdf_files)
)


# ============================================================
# STEP 2 — EXTRACT TEXT FROM ALL PDFs
# ============================================================

pages = []

for pdf_file in pdf_files:

    print(
        f"\nProcessing: {pdf_file.name}"
    )

    reader = PdfReader(
        pdf_file
    )

    print(
        "Pages:",
        len(reader.pages)
    )

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text()

        if text:

            pages.append({
                "text": text,
                "page": page_number,
                "source": pdf_file.name
            })


print(
    "\nTotal pages extracted:",
    len(pages)
)


# ============================================================
# STEP 3 — CHUNK DOCUMENTS
# ============================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = []

for page in pages:

    page_chunks = text_splitter.split_text(
        page["text"]
    )

    for chunk in page_chunks:

        chunks.append({
            "text": chunk,
            "page": page["page"],
            "source": page["source"]
        })


print(
    "\nTotal chunks:",
    len(chunks)
)


# ============================================================
# STEP 4 — LOAD EMBEDDING MODEL
# ============================================================

print(
    "\nLoading embedding model..."
)

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print(
    "Embedding model loaded."
)


# ============================================================
# STEP 5 — DOCUMENT METADATA
# ============================================================

def get_document_metadata(source):

    filename = source.lower()

    if (
        "sql" in filename
        and "tcs" in filename
    ):

        company = "TCS"
        document_type = "SQL Interview"

    elif "eligibility" in filename:

        company = "Multiple Companies"
        document_type = "Eligibility Guide"

    else:

        company = "Unknown"
        document_type = "General"

    return (
        company,
        document_type
    )


# ============================================================
# STEP 6 — CONNECT TO CHROMADB
# ============================================================

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="campus_placement",
    metadata={
        "hnsw:space": "cosine"
    }
)


# ============================================================
# STEP 7 — CREATE EMBEDDINGS
# ============================================================

ids = []

documents = []

embeddings = []

metadatas = []


for i, chunk in enumerate(chunks):

    print(
        f"\rCreating embedding "
        f"{i + 1}/{len(chunks)}",
        end=""
    )

    chunk_embedding = model.encode(
        chunk["text"]
    ).tolist()

    company, document_type = (
        get_document_metadata(
            chunk["source"]
        )
    )

    ids.append(
        f"chunk_{i}"
    )

    documents.append(
        chunk["text"]
    )

    embeddings.append(
        chunk_embedding
    )

    metadatas.append({
        "source": chunk["source"],
        "page": chunk["page"],
        "company": company,
        "document_type": document_type
    })


print()


# ============================================================
# STEP 8 — STORE CHUNKS IN CHROMADB
# ============================================================

collection.upsert(
    ids=ids,
    embeddings=embeddings,
    documents=documents,
    metadatas=metadatas
)


# ============================================================
# STEP 9 — INGESTION SUMMARY
# ============================================================

print(
    "\n========================================"
)

print(
    "Ingestion completed successfully!"
)

print(
    "========================================"
)

print(
    "PDFs:",
    len(pdf_files)
)

print(
    "Pages:",
    len(pages)
)

print(
    "Chunks:",
    len(chunks)
)

print(
    "ChromaDB records:",
    collection.count()
)

print(
    "========================================"
)