"""
Módulo de Ingestão de PDF para Vector Store.

Carrega PDF, divide em chunks, gera embeddings e persiste no PostgreSQL/pgvector.
Usa Google Generative AI para embeddings.
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# Configurações de ambiente
PDF_PATH = os.getenv("PDF_PATH", "document.pdf")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag")
COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME", "pdf_documents")
GOOGLE_EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL", "models/text-embedding-004")

# Parâmetros de chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def get_embeddings():
    """Retorna o modelo de embeddings Google."""
    return GoogleGenerativeAIEmbeddings(model=GOOGLE_EMBEDDING_MODEL)


def ingest_pdf():
    """
    Pipeline de ingestão do PDF.
    
    1. Carrega o PDF
    2. Divide em chunks
    3. Gera embeddings
    4. Persiste no PostgreSQL/pgvector
    """
    print(f"📄 Carregando PDF: {PDF_PATH}")
    
    # 1. Carregar PDF
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"   → {len(documents)} páginas carregadas")
    
    # 2. Dividir em chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"   → {len(chunks)} chunks criados")
    
    # 3. Configurar embeddings
    embeddings = get_embeddings()
    
    # 4. Persistir no PGVector
    print(f"💾 Salvando no PostgreSQL (collection: {COLLECTION_NAME})...")
    
    PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DATABASE_URL,
        pre_delete_collection=True,  # Limpa dados anteriores
    )
    
    print(f"✅ Ingestão concluída! {len(chunks)} chunks indexados.")


if __name__ == "__main__":
    ingest_pdf()