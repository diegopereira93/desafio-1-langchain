# RAG System - Ingestão e Busca Semântica

Sistema de Retrieval-Augmented Generation (RAG) usando LangChain, PostgreSQL com pgvector, Google Embeddings e Groq LLM.

## Requisitos

- Python 3.10+
- Docker e Docker Compose
- Chave de API Google AI (embeddings)
- Chave de API Groq (chat gratuito)

## Configuração

### 1. Variáveis de Ambiente

Copie o arquivo de exemplo e configure suas API keys:

```bash
cp .env.example .env
```

Edite o `.env`:

```env
# Google AI (embeddings) - https://makersuite.google.com/app/apikey
GOOGLE_API_KEY=sua-chave-google

# Groq (chat gratuito) - https://console.groq.com/keys
GROQ_API_KEY=sua-chave-groq
```

### 2. Iniciar Banco de Dados

```bash
docker compose up -d
```

Aguarde o container `postgres_rag` ficar saudável:

```bash
docker ps
```

## Execução

### Configurar Ambiente Virtual

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Passo 1: Ingerir o PDF

```bash
python src/ingest.py
```

Saída esperada:
```
📄 Carregando PDF: document.pdf
   → X páginas carregadas
   → Y chunks criados
💾 Salvando no PostgreSQL (collection: pdf_documents)...
✅ Ingestão concluída! Y chunks indexados.
```

### Passo 2: Iniciar o Chat

```bash
python src/chat.py
```

### Comandos do Chat

| Comando | Ação |
|---------|------|
| `sair`, `exit`, `quit`, `q` | Encerra o chat |
| `Ctrl+C` | Interrompe imediatamente |

## Arquitetura

```
document.pdf → PyPDFLoader → TextSplitter → Google Embeddings → PostgreSQL/pgvector
                                                                     ↓
                  Resposta ← Groq LLM ← Prompt ← Retriever ← Pergunta CLI
```

## Estrutura do Projeto

```
├── docker-compose.yml    # Infraestrutura PostgreSQL + pgvector
├── requirements.txt      # Dependências Python
├── .env                  # Configurações (não versionado)
├── .env.example          # Template de configuração
├── document.pdf          # Fonte de dados
├── src/
│   ├── ingest.py         # Ingestão do PDF
│   ├── search.py         # Busca semântica + RAG chain
│   └── chat.py           # Interface CLI
└── README.md
```

## Tecnologias

- **LangChain**: Framework de orquestração
- **PostgreSQL + pgvector**: Banco de dados vetorial
- **Google AI Embeddings**: Geração de vetores
- **Groq (Llama 3.3 70B)**: LLM para chat (gratuito e rápido)
- **Python**: Linguagem de desenvolvimento