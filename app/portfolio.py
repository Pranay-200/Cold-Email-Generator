import pandas as pd
import uuid
import os

# Use helper module that patches default embedding function before chromadb imports
# This prevents onnxruntime DLL errors
from chromadb_helper import chromadb, embedding_functions


class Portfolio:
    def __init__(self, file_path=None):
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Default to resource/my_portfolio.csv relative to this script
        if file_path is None:
            file_path = os.path.join(script_dir, "resource", "my_portfolio.csv")
        else:
            # If relative path provided, make it relative to script directory
            if not os.path.isabs(file_path):
                file_path = os.path.join(script_dir, file_path)
        self.file_path = file_path
        self.data = pd.read_csv(file_path)
        
        self.chroma_client = chromadb.PersistentClient('vectorstore')
        # Use sentence-transformers embedding function explicitly
        sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        self.collection = self.chroma_client.get_or_create_collection(
            name="portfolio",
            embedding_function=sentence_transformer_ef
        )

    def load_portfolio(self):
        if not self.collection.count():
            for _, row in self.data.iterrows():
                self.collection.add(documents=row["Techstack"],
                                    metadatas={"links": row["Links"]},
                                    ids=[str(uuid.uuid4())])

    def query_links(self, skills):
        return self.collection.query(query_texts=skills, n_results=2).get('metadatas', [])
