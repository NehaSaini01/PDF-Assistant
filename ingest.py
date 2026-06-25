# import os
# from dotenv import load_dotenv
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from utils import CapgeminiEmbeddings

# import uuid

# load_dotenv()
# # print(os.getenv("CAPGEMINI_API_KEY"))

# def ingest_pdf(pdf_paths):
#     # This list will store all chunks from all PDFs
#     all_docs = []

#     for pdf_path in pdf_paths:
#         print(f"Loading PDF: {pdf_path}")

#         # STEP 1: Load PDF and extract text page by page
#         loader = PyPDFLoader(pdf_path)
#         documents = loader.load()

#         if not documents:
#             print(f"Warning: {pdf_path} has no text. Skipping")
#             continue

#         print(f"Loaded {len(documents)} pages from {pdf_path}")

#         # STEP 2: Split large text into smaller chunks
#         splitter = RecursiveCharacterTextSplitter(
#             chunk_size=600,
#             chunk_overlap=150,
#         )

#         # Convert pages into smaller chunks
#         docs = splitter.split_documents(documents)
#         print(f"Created {len(docs)} chunks from {pdf_path}")

#         all_docs.extend(docs)
    
#     # If no content extracted at all → stop execution
#     if not all_docs:
#         raise ValueError("No text extracted from uploaded files")

#     print(f"Total chunks from all PDFs: {len(all_docs)}")
#     # STEP 3: Initialize embedding model
#     embedding_model = CapgeminiEmbeddings(
#         api_key=os.getenv("CAPGEMINI_API_KEY")
#     )

#     os.makedirs("vectorstore", exist_ok=True)
#     # STEP 4: Create FAISS index from document chunks
#     vectorstore = FAISS.from_documents(all_docs, embedding_model)
#     # Save the FAISS index locall
#     # vectorstore.save_local("vectorstore/faiss_index")
#     # print("FAISS index saved")

#     if os.path.exists("vectorstore/faiss_index"):
#         vectorstore=FAISS.load_local(
#             "vectorstore/faiss_index",
#             embedding_model,
#             allow_dangerous_deserialization=True
#         )
#         # vectorstore.add_documents(all_docs)
        
#         ids = [str(uuid.uuid4()) for _ in documents]

#         vectorstore.add_documents(documents, ids=ids)

#     else:
#         vectorstore=FAISS.form_documents(all_docs,embedding_model)
    
#     vectorstore.save_local("vectorstore/faiss_index")


# # if __name__ == "__main__":
#     # Example PDF file path
#     # pdf_files = ["sample.pdf"]   # Put your PDF here

#     # ingest_pdf(["C:/Users/n75/Downloads/CANCER.pdf"])

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from utils import CapgeminiEmbeddings

load_dotenv()

def ingest_pdf(pdf_paths):

    all_docs = []

    for pdf_path in pdf_paths:
        print(f"Loading PDF: {pdf_path}")

        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        if not documents:
            print(f"Skipping empty PDF: {pdf_path}")
            continue

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=150,
        )

        docs = splitter.split_documents(documents)
        all_docs.extend(docs)

    if not all_docs:
        raise ValueError("No text extracted from uploaded files")

    embedding_model = CapgeminiEmbeddings(
        api_key=os.getenv("CAPGEMINI_API_KEY")
    )

    os.makedirs("vectorstore", exist_ok=True)

    index_path = "vectorstore/faiss_index"

    # ✅ LOAD EXISTING INDEX IF EXISTS
    if os.path.exists(index_path):
        vectorstore = FAISS.load_local(
            index_path,
            embedding_model,
            allow_dangerous_deserialization=True
        )

        # ✅ ADD NEW DOCUMENTS (NO IDS NEEDED)
        vectorstore.add_documents(all_docs)

    else:
        # ✅ CREATE NEW INDEX
        vectorstore = FAISS.from_documents(all_docs, embedding_model)

    # ✅ SAVE UPDATED INDEX
    vectorstore.save_local(index_path)

    return vectorstore
