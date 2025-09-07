"""
Script para ingestão de documentos PDF no banco de dados vetorial ChromaDB.

Uso:
  python ingest.py <caminho_para_o_pdf>

O script irá:
1. Carregar o documento PDF especificado.
2. Dividir o documento em chunks de texto.
3. Gerar embeddings para cada chunk usando um modelo local do Ollama.
4. Armazenar os chunks e seus embeddings no ChromaDB.
"""
import os
import sys
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Importa as configurações centralizadas
from config import (
    CHROMA_DB_PATH, 
    CHROMA_COLLECTION_NAME, 
    EMBEDDING_MODEL_NAME
)

def main(pdf_path: str):
    """Função principal para carregar, dividir e incorporar um documento PDF."""
    
    if not os.path.exists(pdf_path):
        print(f"Erro: O arquivo '{pdf_path}' não foi encontrado.")
        return

    print("--- Iniciando o processo de ingestão de dados ---")

    # 1. Carregar o Documento
    print(f"Carregando o documento: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Documento carregado com sucesso. {len(documents)} página(s) encontradas.")

    # 2. Dividir o Documento em Chunks
    print("Dividindo o documento em pedaços (chunks)...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=70)
    chunks = text_splitter.split_documents(documents)
    print(f"Documento dividido em {len(chunks)} pedaços.")

    # 3. Gerar Embeddings e Armazenar
    print(f"Criando embeddings com o modelo '{EMBEDDING_MODEL_NAME}'...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL_NAME)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=CHROMA_DB_PATH
    )

    print("\n--- Processo Concluído com Sucesso! ---")
    print(f"O 'cérebro' do agente foi alimentado com o documento '{os.path.basename(pdf_path)}'.")
    print(f"Total de vetores na collection '{CHROMA_COLLECTION_NAME}': {vectorstore._collection.count()}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python ingest.py <caminho_para_o_pdf>")
        # Cria um diretório 'docs' se não existir, para facilitar
        if not os.path.exists("./docs"):
            os.makedirs("./docs")
        print("Dica: coloque seus PDFs no diretório 'docs' e rode, por exemplo: python ingest.py docs/meu_documento.pdf")
    else:
        main(sys.argv[1])