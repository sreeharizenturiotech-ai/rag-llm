import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import json

# ---------- LOAD DATA ----------
with open("rag_documents.json", "r") as f:
    documents = json.load(f)

texts = [doc["text"] for doc in documents]

# ---------- EMBEDDINGS ----------
embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(texts, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# ---------- LLM ----------
MODEL_NAME = "google/gemma-2-2b-it"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

def retrieve_top_k(query, k=5):
    q_emb = embedder.encode([query]).astype("float32")
    distances, indices = index.search(q_emb, k)
    return [documents[i] for i in indices[0]]

def rag_answer(question, k=5):
    docs = retrieve_top_k(question, k)
    context = "\n\n".join(d["text"] for d in docs)

    prompt = f"""
Answer using ONLY the context below.
If not found, say: I don't know.

Context:
{context}

Question: {question}
Answer:
""".strip()

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=120)

    return tokenizer.decode(outputs[0], skip_special_tokens=True)
