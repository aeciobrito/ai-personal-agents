# Agente de IA Pessoal com RAG

Este projeto implementa um agente de IA pessoal capaz de responder perguntas com base em documentos fornecidos, utilizando uma arquitetura de Retrieval-Augmented Generation (RAG).

## Funcionalidades

- **Base de Conhecimento Local:** Utilize seus próprios documentos (PDFs) como memória para a IA.
- **Modelos Flexíveis:** Suporte para modelos de linguagem rodando localmente (via Ollama) e na nuvem (via APIs como a do Gemini).
- **Roteamento Inteligente:** O LiteLLM atua como um proxy para gerenciar e unificar as chamadas para os diferentes modelos.
- **Busca Avançada:** Utiliza técnicas como Multi-Query Retriever para melhorar a precisão das respostas.

## Arquitetura

- **Frontend:** (A ser implementado) OpenWebUI ou similar.
- **Backend:**
  - **Orquestração:** LangChain
  - **Servidor de Modelos Locais:** Ollama
  - **Proxy de Modelos:** LiteLLM
  - **Banco de Dados Vetorial:** ChromaDB
- **Modelos:**
  - **Embeddings:** `mxbai-embed-large` (local)
  - **LLMs:** Qualquer modelo suportado pelo Ollama ou LiteLLM.

## Configuração

1.  **Clone o repositório:**
    ```bash
    git clone <url_do_seu_repositorio>
    cd <nome_do_repositorio>
    ```

2.  **Crie e ative um ambiente virtual:**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Instale as dependências:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure as chaves de API:**
    - Renomeie o arquivo `.env.example` para `.env`.
    - Adicione sua chave da API do Google na variável `GOOGLE_API_KEY`.

5.  **Baixe os modelos do Ollama:**
    ```bash
    ollama pull mxbai-embed-large
    ollama pull mistral-nemo:12b-instruct-2407-q5_K_M
    # E outros que desejar...
    ```

## Como Executar

1.  **Alimente a Base de Conhecimento:**
    - Coloque seus arquivos PDF no diretório `./docs/`.
    - Rode o script de ingestão para cada documento:
      ```bash
      python ingest.py docs/meu_documento_1.pdf
      ```

2.  **Inicie o Proxy LiteLLM (em um terminal separado):**
    ```bash
    litellm --config config.yaml
    ```

3.  **Inicie a Aplicação de Chat (em outro terminal):**
    ```bash
    python app.py
    ```