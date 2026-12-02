# AI PDF Chatbot

A lightweight, production-ready Retrieval-Augmented Generation (RAG) chatbot built with **Streamlit**, **Google Gemini (`google-genai`)**, **pypdf**, and **FAISS**. Upload one or multiple PDFs, index them in memory, and ask questions with real-time streaming answers and page-level source citations.

## Features

- **Multi-PDF Upload & Indexing:** Upload one or more PDF files, extract text per page, split into overlapping 1,000-character chunks (200-character overlap), and index with `faiss-cpu` in `st.session_state`.
- **Free-Tier Gemini Models:** Uses `gemini-embedding-001` for document/query embeddings and `gemini-3.5-flash-lite` for streaming responses.
- **Grounded Answers & Sources:** Retrieves the top 4 most relevant chunks per question, instructs Gemini to avoid hallucinations when information isn't present, and displays an expandable **Sources** section with exact filenames and page numbers.
- **Flexible Key Configuration:** Reads `GEMINI_API_KEY` from `.env` locally, falls back to `st.secrets` on Streamlit Community Cloud, or accepts a key directly in the sidebar.
- **Graceful Error Handling:** Handles encrypted/corrupted PDFs, empty or scanned image-only PDFs, missing API keys, and Gemini rate-limit errors cleanly.

## Project Structure

```text
.
├── app.py              # Main Streamlit UI and session state orchestration
├── rag_engine.py       # PDF parsing, chunking, FAISS indexing, retrieval, and Gemini streaming
├── requirements.txt    # Minimal pinned dependencies
├── .env.example        # Template for local environment variables
├── .gitignore          # Standard Python, venv, and secret ignores
└── README.md           # Local setup and Streamlit Cloud deployment guide
```

## Run Locally

### 1. Get a Free Gemini API Key
1. Go to [Google AI Studio](https://aistudio.google.com/apikey).
2. Sign in with your Google account and click **Create API key**.

### 2. Set Up the Environment
```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Your API Key
Copy `.env.example` to `.env` and replace `your_key_here` with your actual key:
```bash
cp .env.example .env
```
Then edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```
*(Alternatively, you can skip `.env` and paste your key directly into the sidebar input field when running the app.)*

### 4. Launch the App
```bash
streamlit run app.py
```
Open the local URL printed in the terminal (usually `http://localhost:8501`), upload your PDF(s) in the sidebar, click **Process Documents**, and start chatting!

## Deploy for Free on Streamlit Community Cloud

1. **Push to GitHub:**
   Initialize a Git repository and push these files to a public (or private) GitHub repository. Make sure `.env` is **not** committed (`.gitignore` excludes it automatically).
2. **Create a Streamlit Cloud App:**
   - Sign in at [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
   - Click **New app** and select your repository, branch, and main file path (`app.py`).
3. **Add `GEMINI_API_KEY` in Streamlit Secrets:**
   - Before clicking Deploy (or later under **App settings → Secrets**), paste the following TOML configuration:
     ```toml
     GEMINI_API_KEY = "your_actual_gemini_api_key"
     ```
   - Save your secrets and deploy. The app automatically falls back to `st.secrets["GEMINI_API_KEY"]` when `.env` is not present.
