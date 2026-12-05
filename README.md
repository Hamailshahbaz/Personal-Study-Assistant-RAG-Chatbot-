# Personal Study Assistant (RAG Chatbot)

Upload lecture PDFs, ask questions, and get answers **only from your files** with page numbers. If the answer is not in your files, it says **"I do not know."**

Free to use: local embedding model + ChromaDB + Groq's free LLM tier.

```
PDF -> chunks (with page numbers) -> ChromaDB
Question -> top 4 chunks -> LLM answers from context only -> answer + citations
```

## Files

```
app.py                  Streamlit chat UI
rag.py                  RAG logic (load, chunk, store, retrieve, answer)
evaluate.py             Evaluation script comparing chunk sizes 500 and 1000
eval_questions.json     Test questions (answerable + out-of-scope)
requirements.txt        Python dependencies
.streamlit/config.toml  Lilac theme configuration
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Upload PDFs in the sidebar, click **Process files**, and ask questions.

## Evaluate

1. Put your PDFs in `pdfs/` (uploading through the app saves them there automatically).
2. Add your test questions to `eval_questions.json` (`keywords` and `page` for answerable items, `"answerable": false` for out-of-scope items).
3. Run `python evaluate.py` to compare chunk sizes `500` and `1000`.