from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

DB_FOLDER = "vector_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=DB_FOLDER,
    embedding_function=embedding_model
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0
)

print("Document Q&A Bot Started")
print("Type exit to quit\n")

while True:

    question = input("Ask Question: ")

    if question.lower() == "exit":
        break

    docs = db.similarity_search(
        question,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
Answer ONLY using the context below.

Context:
{context}

Question:
{question}

If the answer is not available in the context,
reply exactly:

Information not available in documents.
"""

    response = llm.invoke(prompt)

    print("\nANSWER:")
    print(response.content)

    print("\nSOURCES:")

    for doc in docs:
        print(
            f"{doc.metadata.get('source')} "
            f"Page {doc.metadata.get('page')}"
        )

    print("\n" + "="*50)