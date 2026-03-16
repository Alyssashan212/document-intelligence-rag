# Document Intelligence RAG

A lightweight retrieval-augmented question answering service for long documents.

## What it does
- Splits long documents into chunks
- Retrieves the most relevant evidence for a question
- Returns an answer grounded in the highest scoring chunks

## Why it is impressive
This shows chunking, retrieval, evidence grounding, and product-style API design without depending on heavyweight proprietary frameworks.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```
## Architecture

Candidate Resume
↓
Text Cleaning
↓
TF-IDF Vectorization
↓
Cosine Similarity
↓
Match Score Output
## Example

Candidate Skills:
Python Machine Learning SQL

Job Description:
Machine Learning Python

Output:

Match Score: 2  
Matched Skills: Python, Machine Learning
