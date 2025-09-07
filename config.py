"""
Arquivo de Configuração Central para o Agente de IA.
"""

# -- Configurações do Banco de Dados Vetorial (ChromaDB) --
# O caminho onde o banco de dados local será armazenado.
CHROMA_DB_PATH = "./chroma_db"
# O nome da "collection" (gaveta) onde os documentos de Direito serão guardados.
CHROMA_COLLECTION_NAME = "direito"
# O diretório onde os documentos para ingestão estão localizados.
DOCS_DIRECTORY = "./docs"


# -- Configurações dos Modelos de IA --
# Modelo de embedding a ser usado. Robusto e ótimo para RAG.
EMBEDDING_MODEL_NAME = "mxbai-embed-large"

# Modelo de LLM padrão a ser usado para gerar respostas.
DEFAULT_LLM_MODEL = "gemini/gemini-1.5-pro-latest" # Usando o Gemini 1.5 Pro como padrão

# Endereço da API do LiteLLM Proxy
LITELLM_API_BASE = "http://localhost:4000"


# -- Configurações do RAG (Retrieval-Augmented Generation) --
# Quantos chunks de texto o retriever deve buscar no ChromaDB.
RETRIEVER_K = 5

# Template de prompt para instruir o LLM sobre como usar o contexto.
RAG_PROMPT_TEMPLATE = """
Você é um assistente especialista. Sua tarefa é responder a pergunta do usuário
baseando-se única e exclusivamente no contexto fornecido.
Se a informação não estiver no contexto, diga "Com base nos documentos fornecidos, não encontrei a informação.".
Seja claro, conciso e direto.

Contexto:
{context}

Pergunta:
{question}

Resposta:
"""

# -- Configuração de Depuração --
# Se True, imprime o contexto recuperado antes de enviar para o LLM.
DEBUG_CONTEXT = True