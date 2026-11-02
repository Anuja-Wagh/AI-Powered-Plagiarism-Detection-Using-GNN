import { motion } from "framer-motion";
import { PieChart, Pie, Cell, BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";
import KnowledgeGraph from "./KnowledgeGraph.jsx";
import Counter from "./Counter.jsx";

const LABEL = { verbatim: "Copied", translation: "Translated", paraphrase: "Paraphrased", idea: "Similar idea" };
const COLOR = { verbatim: "#c0392b", translation: "#d68910", paraphrase: "#7d3c98", idea: "#2e86c1", original: "#c9d3dc" };
const list = { show: { transition: { staggerChildren: 0.04 } } };
const item = { hidden: { opacity: 0 }, show: { opacity: 1 } };

function Stat({ label, note, children, i }) {
  return (
    <motion.div className="stat" initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.08 }}>
      <strong>{children}</strong>
      <span>{label}</span>
      {note && <small>{note}</small>}
    </motion.div>
  );
}

export default function Dashboard({ report }) {
  const { sentences, type_counts, ai, models } = report;
  const chars = (t) => sentences.filter((s) => s.type === t).reduce((n, s) => n + s.text.length, 0);
  const total = sentences.reduce((n, s) => n + s.text.length, 0) || 1;
  const pie = ["verbatim", "translation", "paraphrase", "idea"]
    .map((t) => ({ key: t, name: LABEL[t], value: Math.round((100 * chars(t)) / total) }))
    .filter((d) => d.value > 0);
  const matched = pie.reduce((n, d) => n + d.value, 0);
  if (matched < 100) pie.push({ key: "original", name: "Original", value: 100 - matched });
  const bars = Object.entries(type_counts).map(([k, v]) => ({ name: LABEL[k], count: v, key: k }));
  const aiPct = Math.round(ai.probability * 100);

  return (
    <motion.section className="report" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
      <h2>Report for {report.filename}</h2>
      <div className="stats">
        <Stat i={0} label="Plagiarised" note="copied, translated or paraphrased"><Counter value={report.plagiarism_percent} suffix="%" decimals={1} /></Stat>
        <Stat i={1} label="Authenticity" note="out of 100"><Counter value={report.authenticity_score} decimals={0} /></Stat>
        <Stat i={2} label="Likely AI-written" note={ai.method}><Counter value={aiPct} suffix="%" /></Stat>
        <Stat i={3} label="Language" note={report.language_supported ? "supported" : "not officially supported"}>{report.language}</Stat>
      </div>

      <div className="aibar" aria-hidden="true">
        <motion.div initial={{ width: 0 }} animate={{ width: `${aiPct}%` }} transition={{ duration: 1.1, ease: "easeOut" }} />
      </div>

      {!models.gnn_trained && (
        <p className="notice">Scores use multilingual sentence embeddings only. Train the graph model (microservice/train.py) to add the graph score.</p>
      )}

      <div className="charts">
        <div>
          <h3>Share of the text</h3>
          <ResponsiveContainer width="100%" height={220}>
            <PieChart>
              <Pie data={pie} dataKey="value" nameKey="name" innerRadius={50} outerRadius={85} animationDuration={1200}>
                {pie.map((d) => <Cell key={d.key} fill={COLOR[d.key]} />)}
              </Pie>
              <Tooltip formatter={(v) => `${v}%`} />
            </PieChart>
          </ResponsiveContainer>
        </div>
        <div>
          <h3>Matches by kind</h3>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={bars}>
              <XAxis dataKey="name" fontSize={12} />
              <YAxis allowDecimals={false} fontSize={12} />
              <Tooltip />
              <Bar dataKey="count" animationDuration={1200}>{bars.map((d) => <Cell key={d.key} fill={COLOR[d.key]} />)}</Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <h3>Highlighted text</h3>
      <p className="legend">{Object.keys(LABEL).map((k) => <span key={k}><i style={{ background: COLOR[k] }} />{LABEL[k]}</span>)}</p>
      <motion.p className="doc" dir="auto" variants={list} initial="hidden" animate="show">
        {sentences.map((s) => s.type
          ? <motion.mark key={s.idx} variants={item} className={s.type} title={`${LABEL[s.type]} · ${Math.round(s.score * 100)}% similar · ${s.source}`}>{s.text} </motion.mark>
          : <motion.span key={s.idx} variants={item}>{s.text} </motion.span>)}
      </motion.p>

      <h3>Matched sources</h3>
      {sentences.some((s) => s.type) ? (
        <table>
          <thead><tr><th>Your sentence</th><th>Matches</th><th>Source</th><th>Kind</th><th>Similarity</th></tr></thead>
          <tbody>
            {sentences.filter((s) => s.type).map((s) => (
              <tr key={s.idx}>
                <td dir="auto">{s.text}</td><td dir="auto">{s.matched_text}</td>
                <td>{s.source} ({s.source_lang})</td><td>{LABEL[s.type]}</td><td>{Math.round(s.score * 100)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : <p>No matches found against your reference sources.</p>}

      <h3>Knowledge graph</h3>
      <KnowledgeGraph graph={report.graph} />
    </motion.section>
  );
}
