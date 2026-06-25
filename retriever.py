import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain_community.vectorstores import FAISS
from utils import CapgeminiEmbeddings

load_dotenv()

# Path where FAISS index is stored
VECTORSTORE_PATH = "vectorstore/faiss_index"

def load_vectorstore():
    
    # Initialize embedding model (must match ingestion model)
    embedding_model = CapgeminiEmbeddings(
        api_key=os.getenv("CAPGEMINI_API_KEY")
    )

    try:
        # Load saved FAISS index
        vectorstore = FAISS.load_local(
            VECTORSTORE_PATH,
            embedding_model,
            allow_dangerous_deserialization=True,       # Needed to load pickled FAISS index safely

        )
        print("FAISS loaded")
        return vectorstore

    except Exception as e:
        raise RuntimeError(f"Run ingestion first.\nError: {e}")


# def ask_question(vectorstore, question, chat_history):
    
#     # "k=4" → returns 4 most relevant chunks
#     # results = vectorstore.similarity_search(question, k=4)

#     # Combine retrieved chunks into one context string
#     # context = "\n\n".join([doc.page_content for doc in results])


#     # ✅ Retrieve documents WITH similarity scores
#     docs_and_scores = vectorstore.similarity_search_with_score(question, k=4)

#     # ✅ Filter only highly relevant chunks (Context Compression)
#     filtered_docs = []
#     for doc, score in docs_and_scores:
#         if score < 0.5:   # Lower score = more relevant (tune if needed)
#             filtered_docs.append(doc)

#     # ✅ Fallback if nothing passes filter
#     if not filtered_docs:
#         filtered_docs = [doc for doc, _ in docs_and_scores[:4]]

#     # ✅ ADD THIS LINE (reranking)
#     filtered_docs = sorted(filtered_docs, key=lambda x: len(x.page_content))[:3]

#     # ✅ Build compressed context
#     context = "\n\n".join([doc.page_content for doc in filtered_docs])

#     # Convert chat history into readable string format
#     # history_text = ""
#     # for msg in chat_history:
#         # role = "User" if msg["role"] == "user" else "Assistant"
        
#         # Append each message with role label
#         # history_text += f"{role}: {msg['content']}\n"

#     # ✅ Keep only last 8 messages (memory optimization)
#     recent_history = chat_history[-8:]

#     history_text = ""
#     for msg in recent_history:
#         role = "User" if msg["role"] == "user" else "Assistant"
#         history_text += f"{role}: {msg['content']}\n"

    
# #  Build final prompt for LLM
#     prompt = f"""You are a helpful assistant that answers questions based on the provided document context.
# Conversation:
# {history_text}

# Context:
# {context}

# Question: {question}

# Rules:
# - Use ONLY the context
# - If not found, say "I could not find this in the document"
# - Be concise
# """

#     # Initialize LLM client (Capgemini-hosted API)
#     client = OpenAI(
#         base_url="https://openai.generative.engine.capgemini.com/v1",
#         api_key=os.getenv("CAPGEMINI_API_KEY"),
#     )

#     # Send request to LLM
#     response = client.chat.completions.create(
#         model=os.getenv("MODEL_NAME", "amazon.nova-lite-v1:0"),
#         messages=[
#             {"role": "system", "content": "You are a document assistant"},
#             {"role": "user", "content": prompt}
#         ],
#         temperature=0,      # Temperature 0 → more factual, less creative

#     )
#      # Return final generated answer
#     return response.choices[0].message.content


#     if context.strip():
#         answer = f"""
# 📄 Based on the document:

# {context[:500]}...
# """
#     else:
#         answer = "❌ No relevant information found."

#     return answer

def ask_question(vectorstore, question, chat_history):
    
    # ✅ Step 1: Retrieve documents with scores (increase k for better recall)
    docs_and_scores = vectorstore.similarity_search_with_score(question, k=6)

    # ✅ Step 2: Filter relevant chunks (fix HTML issue: use < not &lt;)
    filtered_docs = []
    for doc, score in docs_and_scores:
        if score < 0.5:   # Lower score = more relevant
            filtered_docs.append(doc)

    # ✅ Fallback if nothing passes
    if not filtered_docs:
        filtered_docs = [doc for doc, _ in docs_and_scores]

    # ✅ Step 3: ✅ PROPER SEMANTIC RERANKING (NEW)
    
    embedding_model = CapgeminiEmbeddings(
        api_key=os.getenv("CAPGEMINI_API_KEY")
    )

    query_embedding = embedding_model.embed_query(question)

    def cosine_similarity(q_vec, d_vec):
        dot = sum(a * b for a, b in zip(q_vec, d_vec))
        norm_q = sum(a * a for a in q_vec) ** 0.5
        norm_d = sum(b * b for b in d_vec) ** 0.5
        return dot / (norm_q * norm_d) if norm_q and norm_d else 0

    scored_docs = []
    for doc in filtered_docs:
        doc_embedding = embedding_model.embed_query(doc.page_content)
        similarity = cosine_similarity(query_embedding, doc_embedding)
        scored_docs.append((doc, similarity))

    # ✅ Sort by semantic similarity
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    # ✅ Keep top 3 best chunks
    final_docs = [doc for doc, _ in scored_docs[:3]]

    # ✅ Step 4: Build context
    context = "\n\n".join([doc.page_content for doc in final_docs])

    # ✅ Step 5: Chat history (same as yours)
    recent_history = chat_history[-8:]

    history_text = ""
    for msg in recent_history:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    # ✅ Step 6: Prompt
    prompt = f"""You are a helpful assistant that answers questions based on the provided document context.

Conversation:
{history_text}

Context:
{context}

Question: {question}

Rules:
- Use ONLY the context
- If not found, say "I could not find this in the document"
- Be concise
"""

    # ✅ Step 7: LLM call
    client = OpenAI(
        base_url="https://openai.generative.engine.capgemini.com/v1",
        api_key=os.getenv("CAPGEMINI_API_KEY"),
    )

    response = client.chat.completions.create(
        model=os.getenv("MODEL_NAME", "amazon.nova-lite-v1:0"),
        messages=[
            {"role": "system", "content": "You are a document assistant"},
            {"role": "user", "content": prompt}
        ],
        temperature=0,
    )

    return response.choices[0].message.content