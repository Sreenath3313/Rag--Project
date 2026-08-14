from dotenv import load_dotenv
import os
from pathlib import Path

from openai import OpenAI
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb


# ============================================================
# STEP 1 — LOAD ENVIRONMENT
# ============================================================

load_dotenv()

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)


# ============================================================
# STEP 2 — LOAD ALL PDF DOCUMENTS
# ============================================================

documents_path = Path("documents")

pdf_files = list(documents_path.glob("*.pdf"))

print("\nPDF files found:")

for pdf_file in pdf_files:
    print("-", pdf_file.name)

print("\nTotal PDFs:", len(pdf_files))


# ============================================================
# STEP 3 — EXTRACT TEXT + METADATA FROM ALL PDFs
# ============================================================

pages = []

for pdf_file in pdf_files:

    print(f"\nProcessing: {pdf_file.name}")

    reader = PdfReader(pdf_file)

    print("Pages:", len(reader.pages))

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


print("\nTotal pages extracted:", len(pages))


# ============================================================
# STEP 4 — CHUNK ALL DOCUMENTS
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


print("\nTotal chunks:", len(chunks))

print("\nFirst chunk:")
print(chunks[0]["text"])

print("\nMetadata:")
print("Source:", chunks[0]["source"])
print("Page:", chunks[0]["page"])


# ============================================================
# STEP 5 — LOAD EMBEDDING MODEL
# ============================================================

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

question = "What are the eligibility requirements for TCS?"

query_embedding = model.encode(question)

print("\nEmbedding length:", len(query_embedding))
print("First 10 values:", query_embedding[:10])


# ============================================================
# STEP 6 — METADATA EXTRACTION
# ============================================================

def get_document_metadata(source):

    filename = source.lower()

    if "sql" in filename and "tcs" in filename:

        company = "TCS"
        document_type = "SQL Interview"

    elif "eligibility" in filename:

        company = "Multiple Companies"
        document_type = "Eligibility Guide"

    else:

        company = "Unknown"
        document_type = "General"

    return company, document_type


# ============================================================
# STEP 7 — CHROMADB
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
# STORE ALL CHUNKS
# ============================================================

ids = []
documents = []
embeddings = []
metadatas = []


for i, chunk in enumerate(chunks):

    print(
        f"\rCreating embedding {i + 1}/{len(chunks)}",
        end=""
    )

    chunk_embedding = model.encode(
        chunk["text"]
    ).tolist()

    company, document_type = get_document_metadata(
        chunk["source"]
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


collection.upsert(
    ids=ids,
    embeddings=embeddings,
    documents=documents,
    metadatas=metadatas
)


print("\nAll chunks stored successfully!")
print("Collection count:", collection.count())

# ============================================================
# QUERY METADATA FILTER
# ============================================================

def get_query_filter(question):

    question_lower = question.lower()

    if "tcs" in question_lower:
        return {"company": "TCS"}

    return None


# ============================================================
# STEP 8 — RETRIEVAL
# ============================================================

question = "What SQL topics should I prepare for TCS interviews?"


# Convert user question into embedding

query_embedding = model.encode(
    question
).tolist()


# Search ChromaDB

query_filter = get_query_filter(question)

if query_filter:

    print("\nApplying metadata filter:")
    print(query_filter)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5,
        where=query_filter
    )

else:

    print("\nNo metadata filter applied.")

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )


print("\nUser Question:")
print(question)


print("\nRetrieved Chunks:")

for i, document in enumerate(
    results["documents"][0]
):

    print(
        f"\n--- Result {i + 1} ---"
    )

    print(document)


print("\nDistances:")
print(results["distances"][0])


print("\nMetadata:")
print(results["metadatas"][0])


# ============================================================
# STEP 9 — LLM GENERATION USING OPENROUTER
# ============================================================

retrieved_documents = results["documents"][0]


context = "\n\n".join(
    retrieved_documents
)


prompt = f"""
You are a campus placement assistant.

Your job is to answer the user's question using ONLY
the information provided in the retrieved context.

Rules:

1. Do not use outside knowledge.
2. Do not invent information.
3. If the answer is not present in the context, say:
"I could not find this information in the provided documents."
4. Give a concise and useful answer.
5. If the context contains a list of relevant topics,
organize them using bullet points.

Context:
{context}

Question:
{question}
"""


response = openrouter_client.chat.completions.create(
    model="openrouter/free",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)


answer = response.choices[0].message.content


print("\nFinal Answer:")
print(answer)


# ============================================================
# STEP 10 — SOURCE CITATIONS
# ============================================================

print("\nSources:")

seen_sources = set()


for metadata in results["metadatas"][0]:

    source = metadata["source"]
    page = metadata["page"]

    key = (
        source,
        page
    )

    if key not in seen_sources:

        print(
            f"- {source} | Page {page}"
        )

        seen_sources.add(key)