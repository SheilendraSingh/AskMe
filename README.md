```
# User question
     |
     v
 +--> Claude decides: need a tool? ---yes---> run tool (Python) --+
 |            |                                                    |
 |            no                                                   |
 |            v                                                    |
 |     submit_answer (answer + explanation + key points)           |
 |                                                                 |
 +------------------ tool result sent back to Claude <-------------+
```
Claude picks the tool, our Python code runs it, the result goes back to Claude,
and this repeats until Claude calls `submit_answer`. This pattern is called
**tool use** (or function calling).

```
#
INGEST (once per document)                RETRIEVE + ANSWER (every question)

 PDF/TXT/MD                                question
    |                                         |
    v  load text                              v  embed (same model)
 chunks (800 chars, 150 overlap)           question vector
    |                                         |
    v  embed (all-MiniLM-L6-v2)               v  similarity search (top 4)
 vectors  --->  ChromaDB  <-----------------  best matching chunks
                                              |
                                              v  passed to Claude as a tool result
                                          answer + explanation + (file, page) citations

```
```
#
genai-project/
├── app.py            # Streamlit chat UI + document upload sidebar
├── agent.py          # The agent loop (calls Claude, runs tools, yields steps)
├── tools.py          # Tool schemas + Python implementations (incl. search_documents)
├── rag.py            # RAG pipeline: load, chunk, embed, store, search
├── docs/             # Your documents (a sample file is included)
├── chroma_db/        # Vector database (created on first indexing)
├── requirements.txt  # Dependencies
├── .env.example      # Template for your API key
└── README.md

```
```
#
| File | Role |
|------|------|
| `tools.py` | Defines what Claude *can* do. Each tool = JSON schema (what Claude sees) + Python function (what runs). |
| `agent.py` | The brain loop. Sends messages, detects `tool_use` blocks, runs tools, returns results, stops on `submit_answer`. |
| `rag.py` | The knowledge layer. Reads files, splits them into chunks, embeds them locally, stores them in ChromaDB and finds the best matches for a question. |
| `app.py` | The face. Chat input, document upload, the agent's steps in an expander, then the answer, explanation and key points. |

```
 #
 Setup and run

bash

# 1. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies (sentence-transformers is a large install)
pip install -r requirements.txt

# 3. Add your API key
cp .env.example .env            # then edit .env and paste your key
#    Get a key at https://console.anthropic.com

# 4. Run
streamlit run app.py

# Try these prompts

- `What is 15% of 2,340, and explain how you calculated it?`
- `Who won the most recent Cricket World Cup? Explain your sources.`
- `According to my documents, why doesn't the calculator use eval?`
- `What step limit does the agent loop use, according to my notes?`
- `Summarize the uploaded PDF in 5 bullet points and cite the pages.`
- `Explain compound interest, then compute 50,000 at 8% for 5 years.`


# How to extend it

1. **Better retrieval**: hybrid search (keyword plus vector), a reranker, query
   rewriting, metadata filters.
2. **Evaluate RAG**: build 20 questions with known source passages and measure
   recall@k (is the right chunk retrieved?) and answer faithfulness.
3. **More tools**: Wikipedia lookup, weather API, sandboxed code runner.
4. **Streaming responses**: use `client.messages.stream(...)`.
5. **Persistent chat memory**: save history to SQLite.
6. **Switch provider**: only `agent.py` talks to the LLM.

# Troubleshooting
```
| Problem | Fix |
|---------|-----|
| `ANTHROPIC_API_KEY is missing` | Create `.env` from `.env.example` and add your key |
| Model not found error | Set `CLAUDE_MODEL` in `.env` to a model your account can use |
| Document search says a package is missing | `pip install -r requirements.txt` (chromadb, sentence-transformers, pypdf) |
| First indexing is very slow | The embedding model is downloading once; later runs are fast |
| PDF gives 0 chunks | It is probably a scanned image PDF with no text layer; run OCR first |
| Answers ignore my documents | Check the sidebar shows them as indexed, and look at "Agent steps" for the relevance scores |
| Web search returns errors | `pip install -U duckduckgo-search`; it is rate limited, so wait and retry |
```
# Tech stack
```
Python, Anthropic Claude API (tool use), Streamlit, ChromaDB (vector store),
sentence-transformers (local embeddings), pypdf, DuckDuckGo search, python-dotenv.
```
