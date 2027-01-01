# BioDoc RAG — Document-Based Bioinformatics Assistant

A small Retrieval-Augmented Generation (RAG-style) application for answering questions from user-provided documents. It chunks documents, embeds each chunk, retrieves semantically similar passages, displays those passages, and cites each source by filename and chunk number.

## Features

- Text chunking with overlapping windows
- Semantic embeddings using `sentence-transformers/all-MiniLM-L6-v2`
- Cosine-similarity retrieval
- Retrieved passages shown with similarity scores
- Source citations (filename + chunk number)
- An explicit “Not found in the provided documents” response when the best match is below a configurable threshold
- Works without an API key

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

- Windows: `.venv\Scripts\activate`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the embedding model and may take a little time. Upload `.txt`, `.md`, or text-based `.pdf` files in the sidebar. The included `documents/bioinformatics_notes.txt` is a sample document.

## How it works

1. Read each uploaded document.
2. Split its text into chunks of 120 words with 25 words of overlap.
3. Convert each chunk into a vector embedding.
4. Embed the user's question and rank chunks by cosine similarity.
5. Display the top passages with source filename, chunk number, and similarity score.
6. If the best score is below the selected threshold, return an explicit not-found response rather than claiming the answer is supported.

## Important limitation

This starter project uses an **extractive** answer: it returns the most relevant passage instead of asking a generative language model to compose a new answer. This keeps the output grounded and avoids requiring an API key. Similarity thresholds are heuristic and do not guarantee that a passage answers the question. Test with both answerable and unanswerable questions, and tune the threshold for your documents.

## Suggested test cases

1. **Answerable:** “What symbol begins a FASTA header?”
   - Expected: the passage says the header starts with `>`, with a source citation.
2. **Answerable:** “What does N mean in the IUPAC DNA alphabet?”
   - Expected: the passage explains that N means any nucleotide (A, C, G, or T).
3. **Unanswerable:** “What is the half-life of aspirin?”
   - Expected: ideally, a not-found response. If a semantically similar passage scores too highly, increase the threshold and test again.

## Project structure

```text
biodoc-rag/
├── app.py
├── requirements.txt
├── README.md
└── documents/
    └── bioinformatics_notes.txt
```

## Submission

Publish the repository publicly on GitHub. Include a screenshot of a successful answer with its retrieved passage and a screenshot of the not-found response if your assignment allows screenshots. Verify the public repository and run instructions in a private/incognito browser window.
