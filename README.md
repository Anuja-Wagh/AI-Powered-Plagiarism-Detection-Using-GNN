# Veritext: multilingual plagiarism detection with sign-in

Rename the product in `frontend/src/brand.js`; replace the logo placeholder `frontend/public/logo.svg`.

```
frontend/      React (Vite) + Framer Motion: sign in/up, animated dashboard, report viewer
backend/       FastAPI + JWT: /auth/signup /auth/login /uploadDocument /checkPlagiarism /getReport/{id} /reports
microservice/  FastAPI AI service: Hugging Face sentence-transformers, knowledge graph, RotatE+GCN+GAT, AI-text score
database/      schema.sql (users, documents, reports, matches, reference_sources)
docker/        Dockerfiles + docker-compose.yml
data/corpus/   reference sentences: <dataset>.<lang>.txt (PAN11, JRC-Acquis, Europarl, Wikipedia, OPUS)
postman/       collection (signup/login store the token automatically)
.vscode/       debug configs, tasks, extension recommendations
```
Flow: React → FastAPI (JWT checked) → AI microservice → MySQL → React. Every document and report belongs to the signed-in user; other users' uploads are never used as references.

## 1. Run everything with Docker Compose
```bash
cd docker
JWT_SECRET="$(openssl rand -hex 32)" docker compose up --build
```
Open http://localhost:3000 (API docs: http://localhost:8000/docs). The first analysis downloads models (internet, a few GB, several minutes); a volume caches them.
If you ran the earlier version, reset the old schema once: `docker compose down -v`.

## 2. Open and run in VS Code
1. **File → Open Folder…** and choose `plagiarism-ai`. Accept the recommended extensions (Python, Debugpy, Docker).
2. Create a venv and install: `python -m venv .venv`, activate it, then
   `pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install torch_geometric -r microservice/requirements.txt -r backend/requirements.txt`
   and `cd frontend && npm install`. Select the venv with **Python: Select Interpreter**.
3. Start MySQL only: **Terminal → Run Task → Database (Docker)** (listens on localhost:3307).
4. Start the services (one of):
   - **Run and Debug → "Backend + AI microservice"**, which launches both under the debugger, or
   - terminals: `cd microservice && uvicorn app:app --port 8001` and
     `cd backend && DATABASE_URL="mysql+pymysql://plag:plagpass@localhost:3307/plagiarism?charset=utf8mb4" GNN_URL=http://localhost:8001 uvicorn main:app --port 8000 --reload`
5. Frontend: `cd frontend && npm start` (http://localhost:3000, proxies `/api` to :8000), or run the **Frontend (npm start)** task.

## 3. Debug step by step
1. **Frontend**: start `npm start`, then run **"Frontend in Chrome"** from Run and Debug; set breakpoints in `src/App.jsx` (`run`) or `src/api.js` (`request`).
2. **Backend**: breakpoints in `backend/auth.py` (`current_user`) and `backend/main.py` (`check_plagiarism`). Sign up in the UI and watch the token being decoded.
3. **Microservice**: breakpoints in `microservice/app.py` (`analyze`), then `kg.py` (`build_graph`) and `gnn.py` (`encode_graph`). Use the Debug Console to inspect `sims`, `rec`, tensor shapes.
4. **API without the UI**: import `postman/plagiarism.postman_collection.json` (or use Thunder Client): signup → uploadDocument → checkPlagiarism → getReport.
5. **Database**: `docker compose exec db mysql -uplag -pplagpass plagiarism -e "select id,email from users"`.
Common failures: 401 means the token expired (sign in again); 502 from `/checkPlagiarism` means the microservice isn't running or is still downloading models; backend hangs on start means MySQL isn't up yet.

## How detection works
Multilingual sentence embeddings retrieve candidate matches from the reference corpus and the user's earlier uploads. Each sentence also becomes a graph (Universal Dependencies edges plus WordNet synset nodes), encoded by RotatE → GCN → GAT with an adversarial language discriminator. Matches are typed as copied, translated, paraphrased or similar idea.

## Limits you should know
- **The graph model has no trained weights.** Until `weights/clgnn.pt` exists (train with `microservice/train.py` on parallel sentences), scoring uses embeddings only; the dashboard says so. No claim is made that this beats other tools: evaluate on PAN11 or your own labelled data and tune `PLAG_THRESHOLD` / `IDEA_THRESHOLD`.
- **Free LLMs:** the AI-text score uses a free Hugging Face RoBERTa detector for English only; other languages get a weak heuristic. Treat it as a hint, never proof.
- You supply the reference corpora (large ones need FAISS). German has no Open Multilingual WordNet data.
- **Before public deployment:** set a strong `JWT_SECRET`, serve over HTTPS, restrict CORS, add rate limiting, and move the token from `localStorage` to an httpOnly cookie if XSS is a concern.
