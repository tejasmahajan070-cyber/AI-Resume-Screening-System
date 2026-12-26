
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load datasets
resume_df = pd.read_csv("data/resumes/cleaned_resume.csv")
job_df = pd.read_csv("data/job_descriptions/cleaned_jobs.csv")

# Load embeddings
resume_embeddings = np.load("vector_db/resume_embeddings.npy")
job_embeddings = np.load("vector_db/job_embeddings.npy")

# Select a job description
job_index = 0
job_embedding = job_embeddings[job_index].reshape(1, -1)

# Calculate cosine similarity
similarity_scores = cosine_similarity(
    resume_embeddings,
    job_embedding
).flatten()

# Add scores to resume dataset
resume_df["Match_Score"] = similarity_scores * 100

# Rank candidates
ranked_candidates = resume_df.sort_values(
    by="Match_Score",
    ascending=False
)

# Display top 10 candidates
print("\nTop 10 Matching Candidates:\n")
print(
    ranked_candidates[["Category", "Match_Score"]]
    .head(10)
    .to_string(index=False)
)

# Save results
ranked_candidates.to_csv(
    "data/resumes/ranked_candidates.csv",
    index=False
)

print("\nResume-Job Matching Completed!")
