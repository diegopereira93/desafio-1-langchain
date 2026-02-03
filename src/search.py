"""
Módulo de Busca Semântica e RAG Chain.

Configura o retriever, prompt template e LLM para responder perguntas.
Usa Google Embeddings para busca e Groq para chat.
"""

import os
from dotenv import load_dotenv
from langchain_postgres import PGVector
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Configurações de ambiente
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag")
COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME", "pdf_documents")
GOOGLE_EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL", "models/text-embedding-004")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


def get_embeddings():
    """Retorna o modelo de embeddings Google."""
    return GoogleGenerativeAIEmbeddings(model=GOOGLE_EMBEDDING_MODEL)


def get_vector_store():
    """Conecta ao vector store existente."""
    embeddings = get_embeddings()
    
    return PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True,
    )


def format_docs(docs):
    """Formata documentos recuperados para o contexto."""
    return "\n\n".join(doc.page_content for doc in docs)


def search_prompt():
    """
    Configura e retorna a RAG chain completa.
    
    Returns:
        chain: Pipeline RAG configurado ou None em caso de erro
    """
    try:
        # 1. Conectar ao vector store
        vector_store = get_vector_store()
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10}  # Top 10 chunks mais relevantes
        )
        
        # 2. Configurar prompt
        prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
        
        # 3. Configurar LLM Groq (gratuito e rápido)
        llm = ChatGroq(
            model=GROQ_MODEL,
            temperature=0,  # Respostas mais determinísticas
        )
        
        # 4. Montar chain: retriever | prompt | llm
        chain = (
            {
                "contexto": retriever | format_docs,
                "pergunta": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        
        return chain
        
    except Exception as e:
        print(f"❌ Erro ao configurar chain: {e}")
        return None