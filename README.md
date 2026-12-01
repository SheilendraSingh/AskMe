# Ask AI: An Agentic AI App With RAG That Answers With Explanations

A GenAI project where a user asks a question and an AI **agent** answers it and
explains how it got there. The agent decides on its own whether to use a tool:
a calculator, web search, a clock, or **document search (RAG)** over the user's
own PDFs and notes.

## 1. What makes it "agentic"?

A plain chatbot sends your question to an LLM and prints the reply.
An **agent** runs a loop:

```
User question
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

## 2. What is RAG, and why is it in this project?

**The problem.** An LLM only knows its training data. It has never read *your*
documents, so it cannot answer questions about them, and if you ask anyway it
may confidently make something up (hallucination). Its knowledge is also frozen
at a cutoff date.

**The fix: Retrieval-Augmented Generation.** Instead of retraining the model
(slow, costly), we **retrieve** the relevant passages from your documents at
question time and hand them to the model, which **generates** an answer from
them and cites the source.

```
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

**Why it was added here (good to say in an interview):**

- It lets the agent answer questions about private content the model never saw.
- It reduces hallucination: the prompt tells Claude to answer only from the
  retrieved passages and to say so when they don't contain the answer.
- It makes answers verifiable: each passage carries its file name, page and a
  relevance score, and the explanation cites them.
- It is cheaper and faster to update than fine-tuning: add or remove a file and
  the knowledge changes immediately.
- It fits the agent design naturally: RAG is just one more **tool**
  (`search_documents`), and the agent decides when it is needed.

## 3. Project structure

```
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

| File | Role |
|------|------|
| `tools.py` | Defines what Claude *can* do. Each tool = JSON schema (what Claude sees) + Python function (what runs). |
| `agent.py` | The brain loop. Sends messages, detects `tool_use` blocks, runs tools, returns results, stops on `submit_answer`. |
| `rag.py` | The knowledge layer. Reads files, splits them into chunks, embeds them locally, stores them in ChromaDB and finds the best matches for a question. |
| `app.py` | The face. Chat input, document upload, the agent's steps in an expander, then the answer, explanation and key points. |

## 4. How the RAG code works

| Step | Function in `rag.py` | What happens |
|------|----------------------|--------------|
| Load | `load_file` | Reads PDF pages (pypdf) or text/markdown files |
| Chunk | `chunk_text` | Splits text into ~800-character pieces with 150 characters of overlap, cutting at sentence or word ends |
| Embed | `SentenceTransformerEmbeddingFunction` | Converts each chunk to a vector with a local model (`all-MiniLM-L6-v2`), so no extra API key |
| Store | `ingest_file` | Saves chunk text, vector, file name and page in ChromaDB (re-uploading a file replaces its old chunks) |
| Retrieve | `search` | Embeds the question, returns the top-k chunks by cosine similarity with a score |
| Use | `search_documents` in `tools.py` | Formats the chunks as a tool result for Claude, labelled as untrusted data |

**Why chunking?** One vector for a whole document blurs every topic together.
Small focused chunks match specific questions much better.

**Why overlap?** A sentence cut at a boundary still appears whole in a
neighbouring chunk.

**Why the same embedding model for questions and documents?** Vectors are only
comparable if they come from the same model.

## 5. Key design decisions (good for viva / interviews)

- **Structured output via a `submit_answer` tool.** The model returns
  `answer`, `explanation` and `key_points` as separate fields, so the UI can
  display each cleanly.
- **`tool_choice: any`.** Claude must call a tool every step, so the loop always
  makes progress. On the last step we force `submit_answer` so it can never end
  without an answer.
- **`MAX_STEPS` guard.** Prevents infinite loops and runaway API cost.
- **Safe calculator.** Uses Python's `ast` module instead of `eval()`.
- **RAG as a tool, not a fixed pipeline.** The agent only searches documents
  when the question needs them, so maths or current-news questions skip it.
- **Prompt-injection awareness.** Document passages and web results are
  labelled as data, and the system prompt says never to follow instructions
  found inside them. (A prompt alone is not a complete defence; keep tools
  read-only and validate inputs in code.)
- **Safe uploads.** Uploaded file names are reduced to their base name so a
  crafted name cannot write outside the `docs/` folder.
- **Generator-based `run_agent`.** Yields each step so the UI can show the
  agent's reasoning trail.
- **Conversation memory.** A compact history of past questions and answers is
  passed in, so follow-ups work.

## 6. Setup and run

```bash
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
```

It opens at http://localhost:8501.

**Using document search**

1. In the sidebar, upload PDF, TXT or MD files and press **Index documents**.
   The first time, a ~90 MB embedding model downloads, so be patient.
2. Ask a question about them. Open "Agent steps" to see the `search_documents`
   call and the passages it found.

You can also index from the command line:

```bash
python rag.py ingest docs/                 # index a folder
python rag.py search "why not use eval?"   # test retrieval without the LLM
```

A sample file, `docs/sample_notes.md`, is included so you can try it at once.

## 7. Try these prompts

- `What is 15% of 2,340, and explain how you calculated it?`
- `Who won the most recent Cricket World Cup? Explain your sources.`
- `According to my documents, why doesn't the calculator use eval?`
- `What step limit does the agent loop use, according to my notes?`
- `Summarize the uploaded PDF in 5 bullet points and cite the pages.`
- `Explain compound interest, then compute 50,000 at 8% for 5 years.`

## 8. How to extend it

1. **Better retrieval**: hybrid search (keyword plus vector), a reranker, query
   rewriting, metadata filters.
2. **Evaluate RAG**: build 20 questions with known source passages and measure
   recall@k (is the right chunk retrieved?) and answer faithfulness.
3. **More tools**: Wikipedia lookup, weather API, sandboxed code runner.
4. **Streaming responses**: use `client.messages.stream(...)`.
5. **Persistent chat memory**: save history to SQLite.
6. **Switch provider**: only `agent.py` talks to the LLM.

## 9. Troubleshooting

| Problem | Fix |
|---------|-----|
| `ANTHROPIC_API_KEY is missing` | Create `.env` from `.env.example` and add your key |
| Model not found error | Set `CLAUDE_MODEL` in `.env` to a model your account can use |
| Document search says a package is missing | `pip install -r requirements.txt` (chromadb, sentence-transformers, pypdf) |
| First indexing is very slow | The embedding model is downloading once; later runs are fast |
| PDF gives 0 chunks | It is probably a scanned image PDF with no text layer; run OCR first |
| Answers ignore my documents | Check the sidebar shows them as indexed, and look at "Agent steps" for the relevance scores |
| Web search returns errors | `pip install -U duckduckgo-search`; it is rate limited, so wait and retry |

## 10. Tech stack

Python, Anthropic Claude API (tool use), Streamlit, ChromaDB (vector store),
sentence-transformers (local embeddings), pypdf, DuckDuckGo search, python-dotenv.
