import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import joblib

# Load data
df = pd.read_csv("data/complaints.csv")

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

print("Generating embeddings...")

embeddings = model.encode(df["complaint_text"].tolist(), convert_to_numpy=True)

# Save embeddings and dataframe
np.save("model/embeddings.npy", embeddings)
joblib.dump(df, "model/complaints_df.joblib")

print("Embeddings saved!")
