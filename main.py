import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

connection_string = os.getenv("DATABASE_URL")

raw_documents = [
    Document(
        page_content="The ACME 9000 Super-Drone features an extended battery life lasting up to 8 hours on a single charge.",
        metadata={"source": "drone_manual.txt"}
    ),
    Document(
        page_content="To reset the ACME 9000 Super-Drone, hold down the power button for 15 seconds until the LED light flashes amber.",
        metadata={"source": "drone_manual.txt"}
    ),
    Document(
        page_content="Warranty coverage for ACME consumer drones is valid for 24 months from the date of official retail purchase.",
        metadata={"source": "warranty_policy.txt"}
    )
]

text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
docs = text_splitter.split_documents(raw_documents)

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

collection_name = "drone_knowledge_collection"

vector_store = PGVector.from_documents(
    documents=docs,
    embedding=embeddings,
    connection=connection_string,
    use_jsonb=True,
)

print(f"Successfully indexed {len(docs)} chunks into PGVector database table.")

retriever = vector_store.as_retriever(search_kwargs={"k": 2})

prompt_template = """
    You are an expert technical support assistant. Answer the question using ONLY the provided context.
    If you donot know the answer based on the context, say "I cannot find that in the manual."
    
    Context:
    {context}
    
    Question: {question}
    Answer: """

prompt = ChatPromptTemplate.from_template(prompt_template)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}

    | prompt
    | llm
    | StrOutputParser()
)

if __name__ == "__main__":
    print("\n--- Testing RAG Application Execution ---")

    query_1 = "How do I perform a hard reset on the drone?"

    print(f"\nUser: {query_1}")

    response_1 = rag_chain.invoke(query_1)

    print(f"AI: {response_1}")

    query_2 = "What is the warranty period?"

    print(f"\nUser: {query_2}")

    response_2 = rag_chain.invoke(query_2)

    print(f"AI: {response_2}")


# Successfully indexed 3 chunks into PGVector database table.
#
# --- Testing RAG Application Execution ---
#
# User: How do I perform a hard reset on the drone?
# AI: To perform a hard reset on the ACME 9000 Super-Drone, hold down the power button for 15 seconds until the LED light flashes amber.
#
# User: What is the warranty period?
# AI: The warranty period is 24 months from the date of official retail purchase.