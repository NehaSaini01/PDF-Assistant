import os
from openai import OpenAI
from langchain_core.embeddings import Embeddings
 
class CapgeminiEmbeddings(Embeddings):
 
    def __init__(self, model="amazon.titan-embed-text-v2:0", api_key=None):
        self.model = model
        self.client = OpenAI(
            base_url="https://openai.generative.engine.capgemini.com/v1",
            api_key=api_key or os.getenv("CAPGEMINI_API_KEY"),
        )
 
    def embed_documents(self, texts):
        # Called during ingestion — converts each PDF chunk to numbers
        embeddings = []
        for text in texts:
            response = self.client.embeddings.create(input=text, model=self.model)
            embeddings.append(response.data[0].embedding)
        return embeddings
 
    def embed_query(self, text):
        # Called during search — converts user question to numbers
        response = self.client.embeddings.create(input=text, model=self.model)
        return response.data[0].embedding
 