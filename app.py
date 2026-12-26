
import streamlit as st
import pandas as pd
import numpy as np
import tempfile
import os

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing import clean_text
from src.resume_parser import parse_resume
from src.explanation import generate_explanation

st.set_page_config(page_title="AI Resume Screening", layout="wide")

st.title("AI Resume Screening & Job Matching System")

st.write("Upload resumes and enter a job description to find matching candidates.")

uploaded_files = st.file_uploader(
    "Upload Resume Files (CSV, PDF, DOCX, TXT)",
    type=["csv", "pdf", "docx", "txt"],
    accept_multiple_files=True
)

job_description = st.text_area("Enter Job Description")

if st.button("Match Resumes"):

    if uploaded_files and job_description:

        model = SentenceTransformer("all-MiniLM-L6-v2")

        job_text = clean_text(job_description)
        job_embedding = model.encode([job_text])

        all_resumes = []

        for file in uploaded_files:

            if file.name.endswith(".csv"):

                df = pd.read_csv(file)

                if "Resume_str" in df.columns:
                    df["Resume_str"] = df["Resume_str"].fillna("")
                    all_resumes.append(df)

                elif "Resume" in df.columns:
                    df["Resume_str"] = df["Resume"].fillna("")
                    all_resumes.append(df)

            else:

                suffix = os.path.splitext(file.name)[1]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(file.getbuffer())
                    temp_path = temp_file.name

                try:
                    resume_text = parse_resume(temp_path)

                    if resume_text and resume_text != "Unsupported file format":

                        df = pd.DataFrame({
                            "Category": [os.path.splitext(file.name)[0]],
                            "Resume_str": [resume_text]
                        })

                        all_resumes.append(df)

                finally:
                    os.remove(temp_path)

        if all_resumes:

            resume_df = pd.concat(
                all_resumes,
                ignore_index=True
            )

            resume_texts = resume_df["Resume_str"].apply(
                clean_text
            ).tolist()

            resume_embeddings = model.encode(resume_texts)

            scores = cosine_similarity(
                resume_embeddings,
                job_embedding
            ).flatten()

            resume_df["Match_Score"] = scores * 100

            ranked = resume_df.sort_values(
                "Match_Score",
                ascending=False
            )

            st.subheader("Ranked Candidates")

            st.dataframe(
                ranked[["Category", "Match_Score"]].head(10),
                use_container_width=True
            )

            st.subheader("AI Match Explanations")

            for _, candidate in ranked.head(10).iterrows():

                st.write("Candidate:", candidate["Category"])

                score = round(candidate["Match_Score"], 2)

                st.write("Match Score:", score, "%")

                with st.spinner("Generating AI explanation..."):

                    try:
                        explanation = generate_explanation(
                            candidate["Resume_str"],
                            job_description,
                            score
                        )

                        st.write("AI Explanation:")
                        st.write(explanation)

                    except Exception as e:
                        st.error(f"AI Explanation Error: {e}")

                st.divider()

        else:
            st.error("No valid resume data found.")

    else:
        st.warning("Please upload resumes and enter a job description.")
