from dotenv import load_dotenv
import os
import json

from openai import OpenAI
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
# STEP 2 — LOAD EMBEDDING MODEL
# ============================================================

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# STEP 3 — CONNECT TO CHROMADB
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
# STEP 4 — GET AVAILABLE METADATA
# ============================================================

def get_available_metadata():

    data = collection.get(
        include=["metadatas"]
    )

    companies = set()
    document_types = set()

    for metadata in data["metadatas"]:

        if metadata.get("company"):

            companies.add(
                metadata["company"]
            )

        if metadata.get("document_type"):

            document_types.add(
                metadata["document_type"]
            )

    return (
        sorted(companies),
        sorted(document_types)
    )


# ============================================================
# STEP 5 — KNOWLEDGE BASE STATISTICS
# ============================================================

def get_knowledge_base_stats():

    data = collection.get(
        include=["metadatas"]
    )

    metadatas = data["metadatas"]

    documents = set()
    pages = set()

    for metadata in metadatas:

        if metadata.get("source"):

            documents.add(
                metadata["source"]
            )

        if (
            metadata.get("source")
            and metadata.get("page") is not None
        ):

            pages.add(
                (
                    metadata["source"],
                    metadata["page"]
                )
            )

    return {
        "documents": len(documents),
        "pages": len(pages),
        "chunks": collection.count()
    }


# ============================================================
# STEP 6 — DYNAMIC QUERY ROUTER
# ============================================================

def get_query_filter(question):

    companies, document_types = (
        get_available_metadata()
    )

    router_prompt = f"""
You are a query router for a campus placement RAG system.

Available companies:
{companies}

Available document types:
{document_types}

User question:
{question}

Determine the most useful metadata filters.

Rules:

1. Select a company only if the question clearly refers
   to one of the available companies.

2. Select a document type only if the question clearly
   requires that type of information.

3. Only use values from the available metadata.

4. Never invent values.

5. Return null when a filter is not useful.

6. If the question is about eligibility and the available
   eligibility document covers multiple companies, do not
   automatically filter by company unless the question
   explicitly identifies a company.

Return ONLY valid JSON:

{{
    "company": null,
    "document_type": null
}}
"""

    try:

        response = openrouter_client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": router_prompt
                }
            ]
        )

        content = (
            response
            .choices[0]
            .message.content
            .strip()
        )

    except Exception as e:

        print(
            "\nRouter API error:"
        )

        print(e)

        print(
            "Using normal semantic search."
        )

        return None


    # ========================================================
    # CLEAN JSON RESPONSE
    # ========================================================

    try:

        if content.startswith("```"):

            content = (
                content
                .replace(
                    "```json",
                    ""
                )
                .replace(
                    "```",
                    ""
                )
                .strip()
            )

        filter_data = json.loads(
            content
        )

    except Exception:

        print(
            "\nRouter failed."
        )

        print(
            "Router response:"
        )

        print(content)

        print(
            "Using normal semantic search."
        )

        return None


    # ========================================================
    # EXTRACT FILTER VALUES
    # ========================================================

    company = filter_data.get(
        "company"
    )

    document_type = filter_data.get(
        "document_type"
    )


    # ========================================================
    # VALIDATE COMPANY
    # ========================================================

    if company not in companies:

        company = None


    # ========================================================
    # VALIDATE DOCUMENT TYPE
    # ========================================================

    if document_type not in document_types:

        document_type = None


    print(
        "\nRouter decision:"
    )

    print(
        "Company:",
        company
    )

    print(
        "Document type:",
        document_type
    )


    # ========================================================
    # TRY COMPANY + DOCUMENT TYPE
    # ========================================================

    if company and document_type:

        combined_filter = {
            "$and": [
                {
                    "company": company
                },
                {
                    "document_type": document_type
                }
            ]
        }

        matching_chunks = collection.get(
            where=combined_filter,
            limit=1
        )

        if matching_chunks["ids"]:

            print(
                "Using combined filter."
            )

            return combined_filter

        print(
            "Combined filter returned no documents."
        )


    # ========================================================
    # TRY DOCUMENT TYPE
    # ========================================================

    if document_type:

        document_filter = {
            "document_type": document_type
        }

        matching_chunks = collection.get(
            where=document_filter,
            limit=1
        )

        if matching_chunks["ids"]:

            print(
                "Using document-type filter."
            )

            return document_filter


    # ========================================================
    # TRY COMPANY
    # ========================================================

    if company:

        company_filter = {
            "company": company
        }

        matching_chunks = collection.get(
            where=company_filter,
            limit=1
        )

        if matching_chunks["ids"]:

            print(
                "Using company filter."
            )

            return company_filter


    # ========================================================
    # NO VALID FILTER
    # ========================================================

    print(
        "No valid metadata filter."
    )

    print(
        "Using normal semantic search."
    )

    return None


# ============================================================
# STEP 7 — RETRIEVE RELEVANT CHUNKS
# ============================================================

def retrieve_documents(
    question,
    n_results=8
):

    # --------------------------------------------------------
    # CREATE QUERY EMBEDDING
    # --------------------------------------------------------

    query_embedding = model.encode(
        question
    ).tolist()


    # --------------------------------------------------------
    # GET DYNAMIC FILTER
    # --------------------------------------------------------

    query_filter = get_query_filter(
        question
    )


    print(
        "\nQuery filter:"
    )

    print(
        query_filter
    )


    # ========================================================
    # FILTERED SEMANTIC SEARCH
    # ========================================================

    if query_filter:

        results = collection.query(
            query_embeddings=[
                query_embedding
            ],
            n_results=n_results,
            where=query_filter
        )


    # ========================================================
    # NORMAL SEMANTIC SEARCH
    # ========================================================

    else:

        results = collection.query(
            query_embeddings=[
                query_embedding
            ],
            n_results=n_results
        )


    # ========================================================
    # PRINT RETRIEVAL INFORMATION
    # ========================================================

    print(
        "\nRetrieved chunks:",
        len(results["documents"][0])
    )


    print(
        "\nDistances:"
    )

    print(
        results.get(
            "distances",
            [[]]
        )[0]
    )


    return results


# ============================================================
# STEP 8 — GENERATE GROUNDED ANSWER
# ============================================================

def generate_answer(
    question,
    results
):

    retrieved_documents = (
        results["documents"][0]
    )

    retrieved_metadatas = (
        results["metadatas"][0]
    )


    # ========================================================
    # BUILD CONTEXT WITH SOURCE INFORMATION
    # ========================================================

    context_parts = []


    for i in range(
        len(retrieved_documents)
    ):

        document = retrieved_documents[i]

        metadata = retrieved_metadatas[i]

        source = metadata.get(
            "source",
            "Unknown"
        )

        page = metadata.get(
            "page",
            "Unknown"
        )

        context_parts.append(
            f"""
SOURCE: {source}
PAGE: {page}

CONTENT:
{document}
"""
        )


    context = "\n\n".join(
        context_parts
    )


    # ========================================================
    # RAG PROMPT
    # ========================================================

    prompt = f"""
You are a campus placement assistant.

Answer the user's question using ONLY the retrieved
document content provided below.

IMPORTANT RULES:

1. Use the retrieved documents as your source of truth.

2. Do not use outside knowledge.

3. Do not invent or assume information.

4. Combine information from multiple retrieved chunks
   when necessary.

5. The complete answer does not have to exist inside
   one single chunk.

6. If multiple chunks contain different parts of the
   answer, combine them into one clear answer.

7. If the documents explicitly say that a requirement
   varies by recruitment drive, mention that.

8. If the requested information genuinely does not exist
   in the retrieved documents, say exactly:

"I could not find this information in the provided documents."

9. Keep the answer concise but useful.

10. Use bullet points when appropriate.

11. Do not mention the RAG pipeline.

12. Do not mention retrieval, embeddings, ChromaDB,
    vector search, or internal processing.

13. Do not mention that you are an AI model.

RETRIEVED DOCUMENTS:

{context}

USER QUESTION:

{question}

Answer based only on the retrieved documents.
"""


    # ========================================================
    # CALL OPENROUTER
    # ========================================================

    try:

        response = openrouter_client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        answer = (
            response
            .choices[0]
            .message.content
        )

        return answer


    except Exception as e:

        print(
            "\nLLM generation error:"
        )

        print(e)

        return (
            "I could not generate an answer "
            "at the moment. Please try again."
        )


# ============================================================
# STEP 9 — FORMAT SOURCES
# ============================================================

def get_sources(results):

    sources = []

    seen_sources = set()


    for metadata in results[
        "metadatas"
    ][0]:

        source = metadata.get(
            "source",
            "Unknown"
        )

        page = metadata.get(
            "page",
            "Unknown"
        )


        key = (
            source,
            page
        )


        if key not in seen_sources:

            sources.append({
                "source": source,
                "page": page
            })

            seen_sources.add(
                key
            )


    return sources


# ============================================================
# STEP 10 — COMPLETE RAG FUNCTION
# ============================================================

def ask_question(question):

    # --------------------------------------------------------
    # RETRIEVE
    # --------------------------------------------------------

    results = retrieve_documents(
        question
    )


    # --------------------------------------------------------
    # GENERATE
    # --------------------------------------------------------

    answer = generate_answer(
        question,
        results
    )


    # --------------------------------------------------------
    # SOURCES
    # --------------------------------------------------------

    sources = get_sources(
        results
    )


    return (
        answer,
        sources
    )