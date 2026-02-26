from pinecone import Pinecone
import json
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize Pinecone with environment variables
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = os.getenv("PINECONE_INDEX_NAME", "customerserviceindex")
index = pc.Index(index_name)



# Define the Pinecone Inference model
# 'multilingual-e5-large' is excellent for Arabic and English
model_id = os.getenv("INFERENCE_MODEL_ID", "multilingual-e5-large")

# Load your Hadhramout Bank QA data
with open('data.json', 'r', encoding='utf-8') as f:
    qa_data = json.load(f)

# Extract texts for batch embedding
texts = [item["text"] for item in qa_data]

# Generate embeddings using Pinecone's managed service
print("Generating embeddings via Pinecone Inference...")
embeddings = pc.inference.embed(
    model=model_id,
    inputs=texts,
    parameters={"input_type": "passage", "truncate": "END"}
)

# Prepare vectors for upsert
vectors_to_upload = []
for i, item in enumerate(qa_data):
    vectors_to_upload.append({
        "id": item["id"], 
        "values": embeddings[i].values, 
        "metadata": {"original_text": item["text"]}
    })

# Upload to your index
index.upsert(vectors=vectors_to_upload)
print(f"Successfully uploaded {len(vectors_to_upload)} vectors for Hadhramout Bank service!")