
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os

# Load cleaned datasets
resume_df = pd.read_csv("data/resumes/cleaned_resume.csv")
job_df = pd.read_csv("data/job_descriptions/cleaned_jobs.csv")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate resume embeddings
resume_texts = resume_df["Resume_str"].fillna("").tolist()
resume_embeddings = model.encode(resume_texts, show_progress_bar=True)

# Generate job description embeddings
job_texts = job_df["description"].fillna("").tolist()
job_embeddings = model.encode(job_texts, show_progress_bar=True)

# Create vector database folder
os.makedirs("vector_db", exist_ok=True)

# Save embeddings
np.save("vector_db/resume_embeddings.npy", resume_embeddings)
np.save("vector_db/job_embeddings.npy", job_embeddings)

# Store resume embeddings in FAISS
dimension = resume_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(resume_embeddings).astype("float32"))

faiss.write_index(index, "vector_db/resume_index.faiss")

print("Resume and Job embeddings generated successfully!")
