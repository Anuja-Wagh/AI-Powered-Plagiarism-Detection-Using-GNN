import { motion } from "framer-motion";

export default function History({ items, onOpen }) {
  if (!items.length) return null;
  return (
    <section>
      <h3>Your recent reports</h3>
      <ul className="history">
        {items.map((r, i) => (
          <motion.li key={r.id} initial={{ opacity: 0, x: -12 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.05 }}>
            <button className="link" onClick={() => onOpen(r.id)}>{r.filename}</button>
            <span>{Math.round(r.plagiarism_percent)}% plagiarised · {Math.round(r.ai_probability * 100)}% AI · {r.created_at.slice(0, 10)}</span>
          </motion.li>
        ))}
      </ul>
    </section>
  );
}
