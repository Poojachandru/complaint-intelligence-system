from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import joblib

# Load stored embeddings + df
embeddings = np.load("model/embeddings.npy", allow_pickle=True)
df = joblib.load("model/complaints_df.joblib")

# Load embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Load classifier + vectorizer
classifier = joblib.load("model/product_classifier.joblib")
vectorizer = joblib.load("model/tfidf_vectorizer.joblib")

# FastAPI app
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request formats
class ComplaintRequest(BaseModel):
    text: str

class SearchRequest(BaseModel):
    query: str
    top_k: int = 3


@app.post("/predict")
def predict_product(data: ComplaintRequest):
    x = vectorizer.transform([data.text])
    prediction = classifier.predict(x)[0]   # FIXED
    return {"prediction": prediction}


@app.post("/search")
def semantic_search(data: SearchRequest):
    # Use embedding_model, NOT classifier
    query_emb = embedding_model.encode([data.query], convert_to_numpy=True)  # FIXED

    # Compute cosine similarity
    similarities = np.dot(embeddings, query_emb.T).squeeze()

    # Get top K similar
    top_idx = similarities.argsort()[-data.top_k:][::-1]

    # Fetch corresponding rows
    results = df.iloc[top_idx][["complaint_id", "product", "company", "complaint_text"]]

    return {"results": results.to_dict(orient="records")}

@app.get("/chart-data")
def chart_data():
    product_counts = df["product"].value_counts().reset_index()
    product_counts.columns = ["product", "count"]
    return {"product_counts": product_counts.to_dict(orient="records")}
