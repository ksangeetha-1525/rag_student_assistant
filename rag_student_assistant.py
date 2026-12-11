"""
Student Academic Performance RAG Assistant

Builds a Retrieval-Augmented Generation (RAG) pipeline using LangChain,
FAISS, HuggingFace embeddings (all-MiniLM-L6-v2), and Groq (Llama 3.1)
to answer factual questions about student marks, overall/subject ranks,
subject toppers, and department averages strictly from provided records.
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Load GROQ_API_KEY from .env file
load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Please add it to your .env file.")

print("✅ Imports successful")

students = [
    {
        "name": "Indhu",
        "dept": "CSE",
        "reg": "109",
        "semester": 8,
        "subjects": {
            "AI": 85, "ML": 88, "DL": 90,
            "DBMS": 92, "CN": 89, "OS": 91
        }
    },
    {
        "name": "Farhan",
        "dept": "CSE",
        "reg": "106",
        "semester": 8,
        "subjects": {
            "AI": 82, "ML": 84, "DL": 86,
            "DBMS": 88, "CN": 85, "OS": 87
        }
    },
    {
        "name": "Charan",
        "dept": "ECE",
        "reg": "103",
        "semester": 8,
        "subjects": {
            "DSP": 90, "VLSI": 92, "EMT": 88,
            "Signals": 91, "Networks": 89, "Control": 90
        }
    },
    {
        "name": "Arun",
        "dept": "CSE",
        "reg": "101",
        "semester": 8,
        "subjects": {
            "AI": 78, "ML": 80, "DL": 82,
            "DBMS": 85, "CN": 81, "OS": 83
        }
    }
]

for s in students:
    s["total_marks"] = sum(s["subjects"].values())
    s["percentage"] = round(s["total_marks"] / len(s["subjects"]), 2)
    s["average_marks"] = s["percentage"]

students = sorted(students, key=lambda x: x["percentage"], reverse=True)

for i, s in enumerate(students, start=1):
    s["rank"] = i

subject_ranks = {}
all_subjects = set()
for s in students:
    all_subjects.update(s["subjects"].keys())

for subject in all_subjects:
    sorted_students = sorted(
        students,
        key=lambda x: x["subjects"].get(subject, -1),
        reverse=True
    )
    subject_ranks[subject] = {
        s["name"]: idx + 1 for idx, s in enumerate(sorted_students)
    }

dept_totals = {}
dept_counts = {}

for s in students:
    dept = s["dept"]
    dept_totals.setdefault(dept, 0)
    dept_counts.setdefault(dept, 0)
    dept_totals[dept] += s["average_marks"]
    dept_counts[dept] += 1

department_averages = {
    dept: round(dept_totals[dept] / dept_counts[dept], 2)
    for dept in dept_totals
}

subject_toppers = {}
for subject in all_subjects:
    topper = max(
        students,
        key=lambda x: x["subjects"].get(subject, -1)
    )
    subject_toppers[subject] = {
        "name": topper["name"],
        "marks": topper["subjects"][subject]
    }

docs = []

for s in students:
    subjects_marks = ", ".join([f"{k}: {v}" for k, v in s["subjects"].items()])
    subject_rank_text = ", ".join(
        [f"{sub} rank: {subject_ranks[sub][s['name']]}" for sub in s["subjects"]]
    )

    docs.append(Document(page_content=f"""
Student Name: {s['name']}
Register Number: {s['reg']}
Department: {s['dept']}
Semester: {s['semester']}

Subjects and Marks:
{subjects_marks}

Average Marks: {s['average_marks']}
Overall Percentage: {s['percentage']}
Overall Rank: {s['rank']}

Subject-wise Ranks:
{subject_rank_text}

This student is overall rank {s['rank']}.
"""))

# Department average docs
for dept, avg in department_averages.items():
    docs.append(Document(
        page_content=f"Department {dept} has an average marks of {avg}."
    ))

# Subject topper docs
for subject, info in subject_toppers.items():
    docs.append(Document(
        page_content=f"{info['name']} is the topper in {subject} with {info['marks']} marks."
    ))

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

prompt = ChatPromptTemplate.from_template(
    """
You are a strict academic data assistant.

Rules:
1. Answer ONLY using the provided context.
2. If the answer is not present, reply exactly:
   "Not available in the data."
3. Do NOT guess or invent values.

Context:
{context}

Question:
{question}

Answer:
"""
)

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)

questions = [
    "What is the average marks of Indhu?",
    "Who is rank 3?",
    "What is the AI rank of Indhu?",
    "Who is rank 1 in DBMS?",
    "What is the average marks of CSE department?",
    "Who is the topper in OS?",
    "What is the rank of Charan?",
    "What is the rank of Arun?",
    "What is the rank of Farhan?",
    "Who is rank 2?"
]

if __name__ == "__main__":
    for q in questions:
        print("Q:", q)
        print("A:", rag_chain.invoke(q).content)
        print("-" * 60)