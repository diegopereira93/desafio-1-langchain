# Desafio: Ingestão e Busca Semântica com LangChain e Postgres

## 1. Objetivo
Desenvolver um sistema de RAG (Retrieval-Augmented Generation) que:
- Realize a **ingestão** de um PDF para o PostgreSQL com extensão `pgvector`.
- Permita a **busca semântica** e respostas a perguntas via interface CLI.
- Responda apenas com base no conteúdo do PDF, tratando perguntas fora de contexto.

## 2. Tecnologias Obrigatórias
- **Linguagem:** Python
- **Framework:** LangChain
- **Banco de Dados:** PostgreSQL + `pgvector`
- **Modelos:** OpenAI ou outros modelos de embedding/chat (Google Gemini, Ollama, etc.)

## 3. Estrutura de Arquivos Exigida
O projeto deve seguir rigorosamente a estrutura abaixo:
- `docker-compose.yml`: Infraestrutura do banco.
- `requirements.txt`: Dependências necessárias.
- `.env.example`: Template de variáveis de ambiente.
- `src/ingest.py`: Script de carregamento (PDF -> Vector Store).
- `src/search.py`: Core da lógica de busca e prompt.
- `src/chat.py`: Interface interactiva de chat (CLI).
- `document.pdf`: Fonte de dados.
- `README.md`: Documentação de execução.

## 4. Requisitos de Implementação
### Ingestão (`src/ingest.py`)
- Carregar o PDF de `PDF_PATH`.
- Dividir o texto em chunks adequados.
- Gerar embeddings e salvar no `PGVector`.

### Busca e Chat (`src/search.py` e `src/chat.py`)
- Configurar o prompt com as regras:
    - Responder apenas com base no contexto.
    - Se não houver informação, responder: "Não tenho informações necessárias para responder sua pergunta."
    - Não inventar ou usar conhecimento externo.
- Implementar o loop de interação no `chat.py`.

## 5. Fluxo de Execução para Entrega
1. `docker compose up -d`
2. `python src/ingest.py`
3. `python src/chat.py`
