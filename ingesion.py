import os

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
load_dotenv()



   


if __name__ == "__main__":
 loader = TextLoader("/Users/sumitverma/ai-projects-repo/ai-projects/mediumblog.txt", encoding="utf-8") 
 documents = loader.load()
 text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)  
 print(f"Number of documents: {len(documents)}")
 chunks = text_splitter.split_documents(documents)
 print(f"Number of chunks: {len(chunks)}")
 embeddings = OpenAIEmbeddings(openai_api_key= os.environ.get("OPENAI_API_KEY"))
 vector_store = PineconeVectorStore.from_documents(chunks, embeddings, index_name= os.environ.get("INDEX_NAME"))
 print("Documents embedded and stored in Pinecone successfully.")
