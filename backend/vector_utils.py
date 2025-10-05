import faiss
import numpy as np
import json
import os
from typing import List, Dict, Any, Optional

# NOTE: You will need to install the sentence-transformers library: pip install sentence-transformers faiss-cpu
from sentence_transformers import SentenceTransformer

# Load embedding model globally (free, local, 384 dimensions)
try:
    model = SentenceTransformer("all-MiniLM-L6-v2")
    EMBEDDING_DIM = 384
except Exception as e:
    print(f"Error loading SentenceTransformer model: {e}")
    model = None
    EMBEDDING_DIM = 384


def generate_embeddings(texts: List[str]) -> np.ndarray:
    """Generate embeddings for a list of texts."""
    if not model:
        print("Embedding model not loaded. Returning empty array.")
        return np.array([])
    
    print(f"  -> Generating {len(texts)} embeddings...")
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def build_faiss_index(data: List[Dict[str, Any]], index_file: str):
    """
    Build FAISS index from Q/A data (using the 'question' field for embedding) and save it.
    """
    print(f"  -> Building index {index_file}...")
    
    if not data:
        index = faiss.IndexFlatL2(EMBEDDING_DIM)
        faiss.write_index(index, index_file)
        print(f"  -> Created empty index at {index_file}.")
        return

    # Use the 'question' field as the queryable text
    questions = [item.get("question", "") for item in data]
    
    embeddings = generate_embeddings(questions)
    dim = embeddings.shape[1]
    
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, index_file)
    print(f" -> Successfully saved FAISS index with {index.ntotal} vectors to {index_file}.")


def load_faiss_index(index_file: str) -> Optional[faiss.Index]:
    """Load FAISS index from file."""
    if not os.path.exists(index_file):
        return None
    try:
        return faiss.read_index(index_file)
    except Exception as e:
        print(f"❌ Error loading FAISS index {index_file}: {e}")
        return None


def load_json(json_file: str) -> List[Dict[str, Any]]:
    """Load Q/A JSON file safely."""
    if not os.path.exists(json_file) or os.path.getsize(json_file) == 0:
        return []
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f"❌ Error decoding JSON file {json_file}: {e}")
        return []


def save_json(json_file: str, data: Any):
    """Save data to JSON file."""
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def search_faiss_index(query: str, index: faiss.Index, data: List[Dict[str, Any]], k: int = 1, threshold: float = 0.5) -> Optional[str]:
    """
    Performs a vector search on the FAISS index and retrieves the answer 
    if the distance is below the threshold.
    """
    if not index or not model:
        print("FAISS index or embedding model not ready.")
        return None
        
    query_embedding = model.encode([query], convert_to_numpy=True)
    
    # Perform the search
    distances, indices = index.search(query_embedding, k)
    
    best_distance = distances[0][0]
    best_index_id = indices[0][0]
    
    print(f"  -> Search results: Index ID {best_index_id}, Distance: {best_distance:.4f}")

    if best_index_id != -1 and best_distance < threshold:
        try:
            return data[best_index_id].get("answer")
        except IndexError:
            print(f"❌ Index ID {best_index_id} out of bounds for data length {len(data)}")
            return None
    else:
        # Not close enough
        return None

# ----------------- COMMENTED OUT: External FAISS support / Gemini fallback -----------------
# If you had an external FAISS index or Gemini model, you would handle it here.
# For now, only the main knowledge base is used.