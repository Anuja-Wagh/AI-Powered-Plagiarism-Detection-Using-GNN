import { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import AuthForm from "./components/AuthForm.jsx";
import Brand from "./components/Brand.jsx";
import UploadForm from "./components/UploadForm.jsx";
import Dashboard from "./components/Dashboard.jsx";
import History from "./components/History.jsx";
import { session, uploadDocument, checkPlagiarism, getReport, listReports } from "./api.js";

export default function App() {
  const [user, setUser] = useState(session.get());
  const [report, setReport] = useState(null);
  const [history, setHistory] = useState([]);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");

  const logout = useCallback(() => { session.clear(); setUser(null); setReport(null); setHistory([]); }, []);
  const fail = useCallback((e) => { if (e.status === 401) logout(); setError(e.message); }, [logout]);
  const refresh = useCallback(() => listReports().then(setHistory).catch(fail), [fail]);

  useEffect(() => { if (user) refresh(); }, [user, refresh]);

  function onAuth(s) { session.set(s); setUser(s); setError(""); }

  async function run(file) {
    setError(""); setReport(null);
    try {
      setStatus("Reading your document");
      const doc = await uploadDocument(file);
      setStatus("Comparing sentences across languages. The first run downloads models and can take a few minutes");
      const check = await checkPlagiarism(doc.document_id);
      setReport(await getReport(check.report_id));
      refresh();
    } catch (e) { fail(e); } finally { setStatus(""); }
  }

  async function open(id) {
    setError("");
    try { setReport(await getReport(id)); window.scrollTo({ top: 0, behavior: "smooth" }); } catch (e) { fail(e); }
  }

  return (
    <AnimatePresence mode="wait">
      {!user ? (
        <motion.main key="auth" className="center" exit={{ opacity: 0 }}>
          <AuthForm onAuth={onAuth} />
        </motion.main>
      ) : (
        <motion.main key="app" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
          <nav>
            <Brand />
            <span className="hint">{user.name}</span>
            <button className="link" onClick={logout}>Sign out</button>
          </nav>
          <UploadForm onSubmit={run} busy={!!status} />
          {status && <p className="status" role="status">{status}…</p>}
          {error && <p className="error" role="alert">{error}</p>}
          <AnimatePresence mode="wait">
            {report && <Dashboard key={report.report_id} report={report} />}
          </AnimatePresence>
          <History items={history} onOpen={open} />
        </motion.main>
      )}
    </AnimatePresence>
  );
}
