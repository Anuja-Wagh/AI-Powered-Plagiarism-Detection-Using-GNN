const BASE = import.meta.env.VITE_API_URL || "/api";
const KEY = "veritext_session";

export const session = {
  get() { try { return JSON.parse(localStorage.getItem(KEY)); } catch { return null; } },
  set(v) { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch {} },
  clear() { try { localStorage.removeItem(KEY); } catch {} },
};

async function request(path, opts = {}) {
  const s = session.get();
  const headers = { ...(opts.headers || {}), ...(s ? { Authorization: `Bearer ${s.token}` } : {}) };
  const res = await fetch(`${BASE}${path}`, { ...opts, headers });
  if (!res.ok) {
    let msg = res.statusText;
    try { const b = await res.json(); msg = typeof b.detail === "string" ? b.detail : "Check the form and try again"; } catch {}
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

const post = (path, body) => request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const signup = (name, email, password) => post("/auth/signup", { name, email, password });
export const login = (email, password) => post("/auth/login", { email, password });
export const uploadDocument = (file) => { const fd = new FormData(); fd.append("file", file); return request("/uploadDocument", { method: "POST", body: fd }); };
export const checkPlagiarism = (document_id) => post("/checkPlagiarism", { document_id });
export const getReport = (id) => request(`/getReport/${id}`);
export const listReports = () => request("/reports");
