# Submission checklist — start here

The assignment asks for a GitHub repository, public application link, API documentation URL (if used) and a video of at most five minutes. Complete in this order.

## 1. Run locally first

1. Extract ZIP. In VS Code select **File → Open Folder**, select the `finbase-rag` folder.
2. Open **Terminal → New Terminal** (PowerShell).
3. Run each line separately:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama list
```
If `qwen2.5:3b` is absent: `ollama pull qwen2.5:3b`. Keep Ollama running.

```powershell
$env:LLM_PROVIDER="ollama"
$env:LLM_MODEL="qwen2.5:3b"
.\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
```
4. Open **http://127.0.0.1:8000**.

### Demo in this order
- What is the foreclosure charge if I close my personal loan in 18 months? (gold fact: 3% plus 18% GST according to FAQ)
- What about after 26 months? (1.5% plus GST, according to FAQ)
- What is the annual fee for the FinBase Metal credit card? (₹4,999 + 18% GST from policy body, demonstrates novel retrieval)
- How do I bake a cake? (not found)
- Open a cited source and inspect the actual document page.

The response footer should say **ollama** for successful model calls. `extractive_fallback` indicates the LLM request failed. Verify provider availability, model name, logs and timeout. The application intentionally refuses unsupported claims.

Run model evaluation in another terminal:
```powershell
$env:LLM_PROVIDER="ollama"
$env:LLM_MODEL="qwen2.5:3b"
.\.venv\Scripts\python.exe evaluate.py --provider ollama --quick
```
Use the full `--provider ollama` evaluation if you have time. Review the actual results. If the evaluation does not pass, do not report a success.

## 2. GitHub repository

Confirm the assessor allows redistribution of the supplied sample PDFs and extracted excerpts on a public repo. If public sharing is not allowed, create a private repo, invite the assessor and confirm how they want the public demo handled.

1. Go to https://github.com/new and create a repository named `finbase-rag-support`. Do not initialize with an additional README or .gitignore.
2. In the terminal inside the project (not the ZIP's parent), run:

```powershell
git init
git add .
git status
git commit -m "Build FinBase RAG support assistant"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/finbase-rag-support.git
git push -u origin main
```

Replace YOUR_USERNAME with your GitHub username. Sign in using Git Credential Manager or GitHub's authorized token workflow; do not share the token. Review the repo in the browser. No API key should appear in files or commit history.

## 3. Public URL with Render

A local Ollama running on your laptop is not available to Render. To use LLMs in the hosted app, configure a hosted provider. This example uses Gemini; obtain a key from https://aistudio.google.com/apikey only if you can use the relevant free quota, and check that your key supports the selected model. Do not enable billing if you do not want paid usage. The public app has no authentication/rate limit, so use a demo-specific key with appropriate quota controls and revoke it after review.

1. In https://dashboard.render.com, choose **New → Web Service**. Link your GitHub repo.
2. Select Python runtime, free instance if available, and the main branch.
3. Use:
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - Health check path: `/api/health`
4. Environment variables:
   - `PYTHON_VERSION` = `3.11.11`
   - `LLM_PROVIDER` = `gemini`
   - `LLM_MODEL` = `gemini-2.5-flash-lite` (or supported equivalent)
   - `GEMINI_API_KEY` = your private key
5. Deploy. Open the Render URL shown by Render. Test the same four key queries and make sure the footer is **gemini**, not fallback. Check `/docs`. Verify in a private browser window without logging in. Cold starts can take time on a free instance.

Alternatively, import `render.yaml` as a Blueprint and fill the required secret. If Gemini quota/model access is unavailable, use `LLM_PROVIDER=extractive` for an honest limited public demo and still demonstrate live local Ollama separately; the hosted demo itself then does not meet the core LLM requirement.

## 4. Record the video

Use OBS Studio or Windows Snipping Tool screen recording, or another screen recorder. Read `VIDEO_SCRIPT.md`. Keep under 5 minutes; show that the hosted model actually works and reveal no key or private information. Mention the offline evaluation and separately report actual LLM smoke/full evaluation results if tested.

## 5. Final submission

- GitHub repository: [paste verified repository URL]
- Public working application: [paste verified Render URL]
- API Swagger: [your verified Render URL]/docs
- Video: [upload video to Google Drive; configure viewer access for evaluator and verify the link]

Check links in a private window before submitting. Do not submit placeholders.
