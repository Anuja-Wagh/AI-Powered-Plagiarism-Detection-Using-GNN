import { useState } from "react";
import { motion } from "framer-motion";
import Brand from "./Brand.jsx";
import { BRAND } from "../brand.js";
import { login, signup } from "../api.js";

export default function AuthForm({ onAuth }) {
  const [mode, setMode] = useState("login");
  const [f, setF] = useState({ name: "", email: "", password: "" });
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value });

  async function submit(e) {
    e.preventDefault();
    setError(""); setBusy(true);
    try {
      const res = mode === "login" ? await login(f.email, f.password) : await signup(f.name, f.email, f.password);
      onAuth({ token: res.token, name: res.name });
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <motion.form className="auth" onSubmit={submit} initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.45 }}>
      <Brand large />
      <p className="hint">{BRAND.tagline}</p>
      <h1>{mode === "login" ? "Sign in" : "Create your account"}</h1>
      {mode === "signup" && (
        <label>Name<input value={f.name} onChange={set("name")} autoComplete="name" required /></label>
      )}
      <label>Email<input type="email" value={f.email} onChange={set("email")} autoComplete="email" required /></label>
      <label>Password
        <input type="password" value={f.password} onChange={set("password")} minLength={8} required
               autoComplete={mode === "login" ? "current-password" : "new-password"} />
        {mode === "signup" && <small>At least 8 characters</small>}
      </label>
      {error && <p className="error" role="alert">{error}</p>}
      <button disabled={busy}>{busy ? "Please wait…" : mode === "login" ? "Sign in" : "Create account"}</button>
      <button type="button" className="link" onClick={() => { setMode(mode === "login" ? "signup" : "login"); setError(""); }}>
        {mode === "login" ? "New here? Create an account" : "Already registered? Sign in"}
      </button>
    </motion.form>
  );
}
