import { useState } from "react";

export default function UploadForm({ onSubmit, busy }) {
  const [file, setFile] = useState(null);
  const [pasted, setPasted] = useState("");

  function submit(e) {
    e.preventDefault();
    const f = file || (pasted.trim() && new File([pasted], "pasted-text.txt", { type: "text/plain" }));
    if (f) onSubmit(f);
  }

  return (
    <form className="upload" onSubmit={submit}>
      <label className="drop">
        <span>{file ? file.name : "Choose a .txt, .pdf or .docx file"}</span>
        <input type="file" accept=".txt,.pdf,.docx" onChange={(e) => setFile(e.target.files[0] || null)} />
      </label>
      <label>
        <span className="hint">Or paste text</span>
        <textarea rows={5} value={pasted} onChange={(e) => setPasted(e.target.value)} disabled={!!file} />
      </label>
      <button disabled={busy || (!file && !pasted.trim())}>{busy ? "Checking…" : "Check document"}</button>
      {file && <button type="button" className="link" onClick={() => setFile(null)}>Remove file</button>}
    </form>
  );
}
