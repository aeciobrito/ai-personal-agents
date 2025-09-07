"""
Aplicação de chat interativa para conversar com um agente de IA (RAG).

Este script inicializa um agente que pode responder a perguntas com base em
documentos previamente ingeridos no ChromaDB. Ele se conecta a um proxy LiteLLM
para usar tanto modelos locais (Ollama) quanto remotos (ex: Gemini).
"""
import requests
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

from config import * # Importa todas as configurações

def get_litellm_models() -> list[str]:
    """Busca os modelos de LLM disponíveis na API do LiteLLM."""
    try:
        response = requests.get(f"{LITELLM_API_BASE}/model/info")
        response.raise_for_status()
        models_data = response.json()
        return [model['model_name'] for model in models_data.get('data', [])]
    except requests.exceptions.RequestException:
        print(f"Erro: Não foi possível conectar ao LiteLLM em '{LITELLM_API_BASE}'.")
        print("Verifique se o proxy LiteLLM está rodando em um terminal separado.")
        return []

def choose_llm_model(available_models: list[str]) -> str:
    """Apresenta os modelos disponíveis e permite ao usuário escolher um."""
    print("\nModelos de LLM disponíveis via LiteLLM:")
    for i, model in enumerate(available_models):
        print(f"{i + 1}: {model}")
    
    try:
        choice = input(f"\nEscolha o número do modelo (padrão é {DEFAULT_LLM_MODEL}, Enter): ")
        llm_model_name = DEFAULT_LLM_MODEL if choice == "" else available_models[int(choice) - 1]
    except (ValueError, IndexError):
        print("Seleção inválida. Usando o modelo padrão.")
        llm_model_name = DEFAULT_LLM_MODEL
    
    print(f"\nUsando o modelo: {llm_model_name}")
    return llm_model_name

def create_rag_chain(llm, retriever):
    """Cria e retorna a cadeia de RAG (Retrieval-Augmented Generation)."""
    
    def print_debug_context(x):
        """Função para imprimir o contexto recuperado, se o modo debug estiver ativo."""
        if DEBUG_CONTEXT:
            print("\n--- CONTEXTO RECUPERADO DO CHROMADB ---")
            for doc in x['context']:
                print(f"Página: {doc.metadata.get('page', 'N/A')} | Trecho: {doc.page_content[:150]}...")
            print("--- FIM DO CONTEXTO ---\n")
        return x

    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | RunnableLambda(print_debug_context)
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

def main():
    """Função principal que executa o loop de chat interativo."""
    load_dotenv()
    print("--- Iniciando o Agente de Consulta Universal ---")

    available_models = get_litellm_models()
    if not available_models:
        return

    llm_model_name = choose_llm_model(available_models)

    print("Carregando a base de conhecimento (ChromaDB)...")
    llm = ChatOpenAI(
        model=llm_model_name,
        openai_api_base=LITELLM_API_BASE,
        openai_api_key="-" # A chave é gerenciada pelo LiteLLM
    )
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL_NAME)
    vectorstore = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
        collection_name=CHROMA_COLLECTION_NAME
    )
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})
    retriever = MultiQueryRetriever.from_llm(retriever=base_retriever, llm=llm)
    print("Base de conhecimento pronta!")

    rag_chain = create_rag_chain(llm, retriever)

    print("\n--- Inicie a conversa com seu agente ---")
    print("Digite 'sair' a qualquer momento para terminar.")

    while True:
        user_question = input("\nSua pergunta: ")
        if user_question.lower() == 'sair':
            break
        
        print("\nBuscando e pensando...")
        response = rag_chain.invoke(user_question)
        print("\nResposta do Agente:")
        print(response)

    print("\n--- Sessão encerrada. Até logo! ---")

if __name__ == "__main__":
    main()