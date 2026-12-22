import os
from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata

load_dotenv()

def main():
    print("Hello from langchain!")


if __name__ == "__main__":
    print("Ingesting....")
    loader = UnstructuredLoader(
        file_path="mediumblog1.txt",
        chunking_strategy="basic",
        max_characters=100000,
    )
    document = loader.load()

    print("splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(document)
    texts = filter_complex_metadata(texts)
    print(f"created {len(texts)} chunks")
    
    embeddings = OllamaEmbeddings(model="bge-m3")

    print("ingesting...")
    Chroma.from_documents(
        documents=texts,
        embedding=embeddings,
        collection_name=os.environ["INDEX_NAME"],
        persist_directory=os.getenv("CHROMA_DB_DIR", "./chroma_db")
    )
    print("finish..")