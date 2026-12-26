# AI Resume Screening & Job Matching System

## 1. Project Overview
The AI Resume Screening & Job Matching System is designed to automate the resume screening process using Artificial Intelligence and Natural Language Processing.

The system analyzes resumes and job descriptions, calculates semantic similarity scores, and ranks candidates based on their suitability for a job.

## 2. Objectives
- Automate resume screening.
- Extract and process resume text.
- Understand job descriptions.
- Calculate semantic similarity between resumes and job descriptions.
- Rank candidates according to matching scores.
- Generate AI-based match explanations.

## 3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Sentence Transformers
- FAISS
- Streamlit
- PDF and document processing libraries

## 4. Project Structure
```text
AI_Resume_Screening/
├── data/
│   ├── resumes/
│   └── job_descriptions/
├── src/
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── matcher.py
│   └── explanation.py
├── vector_db/
├── app.py
├── requirements.txt
└── README.md
```

## 5. Working Process
1. Collect resume and job description datasets.
2. Clean and preprocess text data.
3. Generate semantic embeddings using Sentence Transformers.
4. Store resume embeddings using FAISS.
5. Calculate similarity scores between resumes and job descriptions.
6. Rank candidates based on matching scores.
7. Generate match explanations.
8. Display results using Streamlit.

## 6. How to Run the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run preprocessing:

```bash
python src/preprocessing.py
```

Generate embeddings:

```bash
python src/embeddings.py
```

Run candidate matching:

```bash
python src/matcher.py
```

Generate explanations:

```bash
python src/explanation.py
```

Launch the web application:

```bash
streamlit run app.py
```

## 7. Results
The system successfully compares resumes with job descriptions and ranks candidates based on semantic similarity.

During testing with a Python Developer job description, the system generated the following results:

| Candidate | Match Score |
|---|---:|
| Python Developer | 81.82% |
| Data Analyst | 50.34% |
| Graphic Designer | 35.51% |

## 8. Conclusion
The AI Resume Screening & Job Matching System demonstrates how Artificial Intelligence and semantic similarity can help automate candidate screening and improve the efficiency of recruitment.

## Testing Results

The AI Resume Screening & Job Matching System was tested using different resume profiles and a Python Developer job description.

### Test Cases

| Test Resume | Job Role | Expected Result |
|---|---|---|
| Python Developer | Python Developer | High Match |
| Data Analyst | Python Developer | Medium Match |
| Graphic Designer | Python Developer | Low Match |

### Testing Outcomes

- Resume files were uploaded successfully.
- PDF, DOCX, TXT, and CSV resume parsing was implemented.
- Semantic similarity scores were calculated.
- Candidates were ranked according to match score.
- Gemini AI generated explanations for candidate-job matching.
- Streamlit application displayed ranking and explanations.

### Conclusion

The system successfully performs AI-based resume screening, semantic job matching, candidate ranking, and AI-generated match explanations through a Streamlit interface.
