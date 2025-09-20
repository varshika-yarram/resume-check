# app.py
import streamlit as st
import fitz  # PyMuPDF
from docx import Document
import io
import json
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import pandas as pd
import datetime
import glob

st.set_page_config(page_title="Resume Relevance MVP", layout="wide")

# ---------- Load skills master (fallback if file missing) ----------
SKILLS_FILE = "skills_master.json"
if os.path.exists(SKILLS_FILE):
    try:
        with open(SKILLS_FILE, "r", encoding="utf-8") as f:
            SKILLS_MASTER = json.load(f)
    except Exception:
        SKILLS_MASTER = []
else:
    SKILLS_MASTER = [
        "python", "sql", "excel", "tableau", "powerbi",
        "machine learning", "deep learning", "pandas",
        "numpy", "scikit-learn", "pytorch", "tensorflow",
        "aws", "docker", "communication"
    ]

# ---------- Load embedding model ----------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ---------- Helper functions ----------
def extract_text_from_pdf(file_bytes):
    try:
        text = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                text.append(page.get_text("text"))
        return "\n".join(text)
    except Exception:
        return ""

def extract_text_from_docx(file_bytes):
    try:
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join([p.text for p in doc.paragraphs])
    except Exception:
        return ""

def extract_text(uploaded_file):
    ft = uploaded_file.type
    data = uploaded_file.read()
    if ft == "application/pdf":
        return extract_text_from_pdf(data)
    elif ft in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/msword"]:
        return extract_text_from_docx(data)
    else:
        try:
            return data.decode("utf-8", errors="ignore")
        except Exception:
            return ""

def find_skills(text, skills_master):
    text_lower = text.lower()
    found = []
    for skill in skills_master:
        try:
            score = fuzz.partial_ratio(skill.lower(), text_lower)
        except Exception:
            score = 0
        if score > 80:
            found.append(skill)
    return list(dict.fromkeys([s.strip() for s in found]))

def embed_text(text):
    if not text or len(text.strip()) == 0:
        return np.zeros((384,), dtype=float)
    return model.encode([text])[0]

def cosine_sim(a, b):
    try:
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        return float(np.dot(a, b))
    except Exception:
        return 0.0

# ---------- UI ----------
st.title("Automated Resume Relevance Checker — Final MVP 🚀")

col1, col2 = st.columns(2)
with col1:
    jd_file = st.file_uploader("Upload Job Details (PDF / TXT)", type=["pdf", "txt"])
with col2:
    resume_file = st.file_uploader("Upload Resume (PDF / DOCX)", type=["pdf", "docx"])

if jd_file and resume_file:
    # Extract texts
    jd_text = extract_text(jd_file)
    resume_text = extract_text(resume_file)

    st.subheader("Job Details (preview)")
    st.text_area("JD preview", jd_text[:4000], height=150)
    st.subheader("Resume (preview)")
    st.text_area("Resume preview", resume_text[:4000], height=150)

    # Detect skills
    auto_jd_skills = find_skills(jd_text, SKILLS_MASTER)
    jd_skill_input = st.text_input("Edit/confirm JD skills (comma-separated):", ", ".join(auto_jd_skills))
    jd_skills = [s.strip().lower() for s in jd_skill_input.split(",") if s.strip()]

    resume_skills = find_skills(resume_text, SKILLS_MASTER)
    resume_lower = [r.lower() for r in resume_skills]

    missing = [s for s in jd_skills if s not in resume_lower]
    matched = [s for s in jd_skills if s in resume_lower]

    # Semantic similarity
    jd_emb = embed_text(jd_text)
    resume_emb = embed_text(resume_text)
    cos = cosine_sim(jd_emb, resume_emb)
    sem_score = (cos + 1.0) * 50.0

    # Hard score
    hard_score = (len(matched) / len(jd_skills)) * 100.0 if jd_skills else 50.0

    # Final
    final_score = 0.6 * hard_score + 0.4 * sem_score
    verdict = "High" if final_score >= 75 else ("Medium" if final_score >= 50 else "Low")

    # Results
    st.subheader("Result")
    if verdict == "High":
        st.markdown(f"<h2 style='color:green'>✅ Score: {final_score:.1f} — {verdict}</h2>", unsafe_allow_html=True)
    elif verdict == "Medium":
        st.markdown(f"<h2 style='color:orange'>⚠️ Score: {final_score:.1f} — {verdict}</h2>", unsafe_allow_html=True)
    else:
        st.markdown(f"<h2 style='color:red'>❌ Score: {final_score:.1f} — {verdict}</h2>", unsafe_allow_html=True)

    st.write("**Matched Skills ✅:**", matched)
    st.write("**Missing Skills ❌:**", missing)

    # Suggestions
    st.subheader("Improvement Suggestions")
    if verdict == "High":
        st.success("Great match! Resume already highlights the required skills. Keep projects and certifications updated.")
    else:
        if missing:
            st.info(f"Add missing skills: {', '.join(missing)} in your resume (Skills or Projects section).")
        if verdict == "Medium":
            st.info("Add more detailed project descriptions with measurable results.")
        if verdict == "Low":
            st.warning("Add more relevant projects, internships, or certifications aligned with the job role.")

    # Save results
    results_csv = "results.csv"
    now = datetime.datetime.now().isoformat()
    result_row = {
        "timestamp": now,
        "jd_preview": jd_text[:200].replace("\n", " "),
        "jd_skills": "|".join(jd_skills),
        "resume_filename": getattr(resume_file, "name", "uploaded_resume"),
        "resume_skills": "|".join(resume_skills),
        "final_score": round(final_score, 1),
        "verdict": verdict,
        "matched": "|".join(matched),
        "missing": "|".join(missing)
    }
    if os.path.exists(results_csv):
        df_existing = pd.read_csv(results_csv)
        df = pd.concat([df_existing, pd.DataFrame([result_row])], ignore_index=True)
    else:
        df = pd.DataFrame([result_row])
    df.to_csv(results_csv, index=False)
    st.success(f"Saved to {results_csv}")
    st.download_button("⬇️ Download results CSV", df.to_csv(index=False).encode("utf-8"), "results.csv", "text/csv")

    # Batch
    st.markdown("---")
    st.subheader("Batch Processing (resumes folder)")
    if st.button("Run batch on 'resumes/' folder"):
        folder = "resumes"
        files = glob.glob(folder + "/*")
        if not files:
            st.error("No files found in 'resumes/'. Please put PDF/DOCX resumes there.")
        else:
            batch_rows = []
            for fpath in files:
                try:
                    with open(fpath, "rb") as fh:
                        b = fh.read()
                    if fpath.lower().endswith(".pdf"):
                        rtext = extract_text_from_pdf(b)
                    elif fpath.lower().endswith(".docx"):
                        rtext = extract_text_from_docx(b)
                    else:
                        rtext = ""
                    rskills = find_skills(rtext, SKILLS_MASTER)
                    r_emb = embed_text(rtext)
                    c = cosine_sim(jd_emb, r_emb)
                    sscore = (c + 1.0) * 50.0
                    matched_local = [s for s in jd_skills if s in [x.lower() for x in rskills]]
                    hscore = (len(matched_local) / len(jd_skills)) * 100.0 if jd_skills else 50.0
                    final = 0.6 * hscore + 0.4 * sscore
                    verdict_local = "High" if final >= 75 else ("Medium" if final >= 50 else "Low")
                    batch_rows.append({
                        "file": os.path.basename(fpath),
                        "resume_skills": "|".join(rskills),
                        "final_score": round(final, 1),
                        "verdict": verdict_local
                    })
                except Exception as e:
                    batch_rows.append({"file": os.path.basename(fpath), "error": str(e)})

            batch_df = pd.DataFrame(batch_rows)
            outname = f"batch_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            batch_df.to_csv(outname, index=False)
            st.success(f"Batch done. Saved to {outname}")
            st.dataframe(batch_df)

