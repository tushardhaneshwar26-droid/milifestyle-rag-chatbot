# Deploying the MiLifestyle RAG Chatbot to Streamlit Community Cloud

## Files Needed for Deployment
- `app.py` — Streamlit UI entry point
- `rag_engine.py` — FAISS vector store (`text-embedding-3-small`) + `deepseek-chat` RAG chain
- `document_data.py` — Hardcoded 3-page MiLifestyle Marketing Global Pvt. Ltd. handbook
- `requirements.txt` — Python dependencies for Streamlit Cloud
- `.streamlit/config.toml` — Headless server and theme settings
- `.gitignore` — Ensures `.env` and `.streamlit/secrets.toml` are never committed to Git

## Run Locally
```powershell
uv run streamlit run app.py
```
Keys are read automatically from `.env` (`OPENAI_API_KEY` and `DEEPSEEK_API_KEY`).

## Deploy to Streamlit Community Cloud
1. Initialize/push this folder to a GitHub repository (`.gitignore` already excludes `.env`, `.venv/`, and `.streamlit/secrets.toml`).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings** -> **Secrets** and add:
   ```toml
   OPENAI_API_KEY = "sk-your-openai-api-key"
   DEEPSEEK_API_KEY = "sk-your-deepseek-api-key"
   ```
5. Click **Deploy**. Streamlit Cloud will install `requirements.txt`, build the FAISS index using `text-embedding-3-small`, and serve the app.
