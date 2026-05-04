import os
import pandas as pd
import pdfplumber
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# TEXT EXTRACTION
# ----------------------------
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text

def extract_text_from_docx(file):
    doc = Document(file)
    return " ".join([para.text for para in doc.paragraphs])

# ----------------------------
# LOAD RESUMES
# ----------------------------
def load_resumes(folder):
    texts = []
    names = []

    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        if file.endswith(".pdf"):
            text = extract_text_from_pdf(path)
        elif file.endswith(".docx"):
            text = extract_text_from_docx(path)
        else:
            continue

        texts.append(text)
        names.append(file)

    return names, texts

# ----------------------------
# MAIN LOGIC
# ----------------------------
def screen_resumes(resume_folder, job_desc):

    names, resumes = load_resumes(resume_folder)

    documents = [job_desc] + resumes

    tfidf = TfidfVectorizer(stop_words="english")
    matrix = tfidf.fit_transform(documents)

    scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

    results = pd.DataFrame({
        "Resume": names,
        "Score": scores
    })

    results = results.sort_values(by="Score", ascending=False)

    # Shortlist threshold
    results["Decision"] = results["Score"].apply(
        lambda x: "Shortlisted" if x > 0.3 else "Rejected"
    )

    return results

# ----------------------------
# RUN
# ----------------------------
if __name__ == "__main__":

    job_description = """
    Looking for Python Developer with skills in Python,
    Machine Learning, Pandas, NumPy, SQL, Data Analysis
    """

    results = screen_resumes("resumes", job_description)

    print(results)

    results.to_csv("outputs/results.csv", index=False)