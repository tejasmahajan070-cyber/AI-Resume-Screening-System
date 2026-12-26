
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    api_key=os.getenv("GOOGLE_API_KEY")
)

def generate_explanation(resume_text, job_description, match_score):

    prompt = f"""
    You are an AI Resume Screening Assistant.

    Job Description:
    {job_description}

    Candidate Resume:
    {resume_text}

    Match Score:
    {match_score}%

    Explain:
    1. Why this candidate matches the job.
    2. Relevant skills and experience.
    3. Missing skills or improvement areas.

    Give a short and clear explanation.
    """

    response = llm.invoke(prompt)

    return response.text


if __name__ == "__main__":

    resume = "Python developer with experience in Python, SQL and Machine Learning."

    job = "Looking for Python developer with SQL and Machine Learning skills."

    score = 85

    explanation = generate_explanation(resume, job, score)

    print("AI Explanation:")
    print(explanation)
