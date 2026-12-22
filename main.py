import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter

load_dotenv()
print("initializing component...")

embeddings = OllamaEmbeddings(model="bge-m3")
llm = ChatOllama(model="qwen3:1.7b")

vectorstore = Chroma(collection_name=os.environ["INDEX_NAME"], embedding_function=embeddings, persist_directory=os.getenv("CHROMA_DB_DIR", "./chroma_db"))

retriever = vectorstore.as_retriever(search_kwargs={"k":3})

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only the following context:
    {context}

    Question: {question}
    Provide a detailed answer:
    """
)

def format_docs(docs):
    """Formate retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_with_lcel():
    """
    Create a retrieval chains using LCEL (langchain expression language)
    Returns a chain that can be invoked with {"question": "..."}
    """
    retrieval_chain = (
        RunnablePassthrough.assign(
            context= itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain


if __name__ == "__main__":
    print("Retrieving...")

    query = "what is pinecone in machine learning? "

    print("\n" + "=" * 70)
    print("Implementation 0: Raw LLM Invocation (No RAG)")
    print("=" * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print("\nAnswer:")
    print(result_raw.content)

    print("\n" + "=" * 70)
    print("Implementation 1: RAG with LCEL")
    print("=" * 70)
    chain_with_lcel = retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)