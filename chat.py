from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


vector_db = QdrantVectorStore.from_existing_collection(
    embedding=embedding_model,
    url="http://localhost:6333",
    collection_name = "learning-rag"
)

# take user input

user_query = input("ask something..")

search_result = vector_db.similarity_search(query=user_query)

context = "\n\n\n".join([f"Page Content:{result.page_content}\nPage Number:{result.metadata['page_label']}\nFile Locationg:{result.metadata['source']}"
                         for result in search_result])

SYSTEM_PROMPT = f"""
    you are helpfull AI Assistant who answer user query based on the available
    context retieved from a pdf file along with page_contents ans page number

    You should ony ans the user based following context and navigate the use to
    open the right page number to know more

    Context: {context}
"""

# send prompt to Gemini
response = client.models.generate_content(
    model="gemini-3-flash-preview",
    contents=f"{SYSTEM_PROMPT}\n\nUser Question: {user_query}"
)

print("\nAnswer:\n")
print(response.text)