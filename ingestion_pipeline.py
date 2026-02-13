import os 
from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()


def load_data(dir_path = "docs"):
    print("Loading data...")

    if not os.path.exists(dir_path):
        raise FileNotFoundError(f"Directory {dir_path} does not exist.")
    
    loader = DirectoryLoader(
        path=dir_path,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    document = loader.load()

    if len(document) == 0:
        raise FileNotFoundError(f"No .txt file found in {dir_path}")
    
    for i,doc in enumerate(document[:2]):
        print(f"\n Document {i+1}: ")
        print(f"    Source: {doc.metadata['source']}")
        print(f"    Content Length: {len(doc.page_content)} characters")
        print(f"    Content preview: {doc.page_content[:20]}....")
        print(f"    metadata: {doc.metadata}")

    
    return document 
     

def split_document(documents, chunk_size = 800, chunk_overlap = 0):
    print("Splitting documents into chunks.....")

    text_splitter = CharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap= chunk_overlap
    )

    chunks = text_splitter.split_documents(documents)

    if chunks:

        for i, chunk in enumerate(chunks[:5]):
            print(f"\n=== Chunk {i+1} ===")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print(f"Content:")
            print(chunk.page_content)
            print("_"*50)

        if len(chunks) > 5:
            print(f"\n.. and {len(chunks)-5} more chunks")
        
    return chunks

def create_vector_store(chunks,persist_directory = "db/chroma_db"):
    print("Creating embeddings and storing in ChromaDB.....")
    
    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

    print("----- Creating Vector Store -----")
    vectorstore = Chroma.from_documents(
        documents= chunks,
        embedding = embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}

    )

    print("___ Finished creating vector store___")

    print(f"Vector store created and saved to {persist_directory}")

    return vectorstore

def main():
    print("Ingestion pipeline started.")


    # Load the files 
    documents = load_data(dir_path="docs")
    
    # Chunking the files
    chunks = split_document(documents)

    # Store chunks in vector db
    vector_store = create_vector_store(chunks)

if __name__ == "__main__":
    main()