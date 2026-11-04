import io, json, os, time

import httpx
from docx import Document
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pypdf import PdfReader
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from auth import EMAIL_RE, current_user, hash_password, make_token, verify_password

DB_URL = os.getenv(
    "DATABASE_URL",
    "mysql+pymysql://plag:plagpass@db:3307/plagiarism?charset=utf8mb4"
)
GNN_URL = os.getenv("GNN_URL", "http://localhost:8001")
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Veritext API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def make_engine():
    eng = create_engine(DB_URL, pool_pre_ping=True)
    for _ in range(40):                      # wait for MySQL to come up
        try:
            with eng.connect():
                return eng
        except Exception:
            time.sleep(2)
    raise RuntimeError("MySQL is not reachable")


engine = make_engine()


def extract_text(name: str, data: bytes) -> str:
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "txt":
        return data.decode("utf-8", errors="replace")
    if ext == "pdf":
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    if ext == "docx":
        return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    raise HTTPException(400, "Unsupported file type. Upload .txt, .pdf or .docx")


@app.get("/health")
def health():
    return {"ok": True}


# ---------- auth ----------
class SignupReq(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(max_length=255)
    password: str = Field(min_length=8, max_length=128)


class LoginReq(BaseModel):
    email: str
    password: str


@app.post("/auth/signup")
def signup(req: SignupReq):
    email = req.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(422, "Enter a valid email address")
    try:
        with engine.begin() as c:
            uid = c.execute(text("INSERT INTO users (name, email, password_hash) VALUES (:n,:e,:p)"),
                            {"n": req.name.strip(), "e": email, "p": hash_password(req.password)}).lastrowid
    except IntegrityError:
        raise HTTPException(409, "An account with this email already exists")
    return {"token": make_token(uid), "name": req.name.strip()}


@app.post("/auth/login")
def login(req: LoginReq):
    with engine.connect() as c:
        u = c.execute(text("SELECT id, name, password_hash FROM users WHERE email=:e"),
                      {"e": req.email.strip().lower()}).mappings().first()
    if not u or not verify_password(req.password, u["password_hash"]):
        raise HTTPException(401, "Email or password is incorrect")
    return {"token": make_token(u["id"]), "name": u["name"]}


# ---------- documents & reports (all scoped to the signed-in user) ----------
@app.post("/uploadDocument")
async def upload_document(file: UploadFile = File(...), user_id: int = Depends(current_user)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File larger than 10 MB")
    content = extract_text(file.filename or "document.txt", data).strip()
    if len(content.split()) < 5:
        raise HTTPException(400, "Could not extract enough text from this file")
    with engine.begin() as c:
        r = c.execute(text("INSERT INTO documents (user_id, filename, content, char_count) VALUES (:u,:f,:c,:n)"),
                      {"u": user_id, "f": file.filename, "c": content, "n": len(content)})
        return {"document_id": r.lastrowid, "filename": file.filename, "chars": len(content)}


class CheckReq(BaseModel):
    document_id: int
    use_external: bool = False      # opt-in: query CrossRef / Semantic Scholar / arXiv


@app.post("/checkPlagiarism")
def check_plagiarism(req: CheckReq, user_id: int = Depends(current_user)):
    with engine.connect() as c:
        doc = c.execute(text("SELECT id, content FROM documents WHERE id=:i AND user_id=:u"),
                        {"i": req.document_id, "u": user_id}).mappings().first()
        if not doc:
            raise HTTPException(404, "Document not found")
        refs = c.execute(text("SELECT filename, language, content FROM documents WHERE id<>:i AND user_id=:u "
                              "ORDER BY id DESC LIMIT 50"), {"i": req.document_id, "u": user_id}).mappings().all()
    payload = {"text": doc["content"], "use_external": req.use_external,
               "references": [{"source": r["filename"], "text": r["content"], "lang": r["language"]} for r in refs]}
    try:
        res = httpx.post(f"{GNN_URL}/analyze", json=payload, timeout=900)
        res.raise_for_status()
    except httpx.HTTPError as e:
        raise HTTPException(502, f"AI service error: {e}")
    result = res.json()
    with engine.begin() as c:
        rid = c.execute(text("INSERT INTO reports (document_id, plagiarism_percent, ai_probability, language, result) "
                             "VALUES (:d,:p,:a,:l,:r)"),
                        {"d": req.document_id, "p": result["plagiarism_percent"], "a": result["ai"]["probability"],
                         "l": result["language"], "r": json.dumps(result)}).lastrowid
        c.execute(text("UPDATE documents SET language=:l WHERE id=:i"), {"l": result["language"], "i": req.document_id})
        for s in result["sentences"]:
            if s["type"]:
                c.execute(text("INSERT INTO matches (report_id, sentence_idx, sentence, source, matched_text, similarity, match_type) "
                               "VALUES (:r,:i,:s,:src,:m,:sim,:t)"),
                          {"r": rid, "i": s["idx"], "s": s["text"], "src": s["source"], "m": s["matched_text"],
                           "sim": s["score"], "t": s["type"]})
    return {"report_id": rid, "plagiarism_percent": result["plagiarism_percent"],
            "ai_probability": result["ai"]["probability"], "language": result["language"]}


@app.get("/getReport/{report_id}")
def get_report(report_id: int, user_id: int = Depends(current_user)):
    with engine.connect() as c:
        row = c.execute(text("SELECT r.id, r.document_id, r.created_at, r.result, d.filename FROM reports r "
                             "JOIN documents d ON d.id=r.document_id WHERE r.id=:i AND d.user_id=:u"),
                        {"i": report_id, "u": user_id}).mappings().first()
    if not row:
        raise HTTPException(404, "Report not found")
    result = json.loads(row["result"]) if isinstance(row["result"], str) else row["result"]
    return {"report_id": row["id"], "document_id": row["document_id"], "filename": row["filename"],
            "created_at": str(row["created_at"]), **result}


@app.get("/reports")
def list_reports(user_id: int = Depends(current_user)):
    with engine.connect() as c:
        rows = c.execute(text("SELECT r.id, d.filename, r.plagiarism_percent, r.ai_probability, r.created_at "
                              "FROM reports r JOIN documents d ON d.id=r.document_id WHERE d.user_id=:u "
                              "ORDER BY r.id DESC LIMIT 20"), {"u": user_id}).mappings().all()
    return [{**dict(r), "created_at": str(r["created_at"])} for r in rows]
