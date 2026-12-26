
import re
import nltk
import pandas as pd
from nltk.corpus import stopwords

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))


def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text)
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)


if __name__ == "__main__":
    df = pd.read_csv("data/resumes/Resume.csv")
    print(df.columns.tolist())

    df["Resume_str"] = df["Resume_str"].apply(clean_text)

    df.to_csv("data/resumes/cleaned_resume.csv", index=False)

    print("Resume preprocessing completed!")

 
if __name__ == "__main__":
    # Resume dataset
    resume_df = pd.read_csv("data/resumes/Resume.csv")
    resume_df["Resume_str"] = resume_df["Resume_str"].apply(clean_text)
    resume_df.to_csv("data/resumes/cleaned_resume.csv", index=False)

    # Job description dataset
    job_df = pd.read_csv("data/job_descriptions/fake_job_postings.csv")

    text_columns = ["title", "description", "requirements", "company_profile", "benefits"]

    for column in text_columns:
        job_df[column] = job_df[column].apply(clean_text)

    job_df.to_csv("data/job_descriptions/cleaned_jobs.csv", index=False)

    print("Resume and Job Description preprocessing completed!")
   
