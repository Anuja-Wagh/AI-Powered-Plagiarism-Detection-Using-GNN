import { motion } from "framer-motion";
const REL_COLOR = { seq: "#b8c2cc", has_synset: "#2e86c1" };

export default function KnowledgeGraph({ graph }) {
  if (!graph?.nodes?.length) return <p>No graph available.</p>;
  const W = 760, H = 460, cx = W / 2, cy = H / 2;
  const tokens = graph.nodes.filter((n) => n.kind === "token");
  const synsets = graph.nodes.filter((n) => n.kind === "synset");
  const pos = {};
  tokens.forEach((n, i) => {                       // words on the outer ring, in sentence order
    const a = (2 * Math.PI * i) / tokens.length - Math.PI / 2;
    pos[n.id] = [cx + 300 * Math.cos(a), cy + 175 * Math.sin(a)];
  });
  synsets.forEach((n, i) => {                      // shared concepts (WordNet) on the inner ring
    const a = (2 * Math.PI * i) / Math.max(synsets.length, 1);
    pos[n.id] = [cx + 130 * Math.cos(a), cy + 75 * Math.sin(a)];
  });
  return (
    <div className="graph">
      <p className="hint" dir="auto">{graph.sentence}</p>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Syntactic and semantic knowledge graph">
        {graph.edges.map((e, i) => (
          <motion.line key={i} initial={{ opacity: 0 }} animate={{ opacity: e.rel === "seq" ? 0.5 : 0.9 }} transition={{ delay: 0.3 + i * 0.004 }} x1={pos[e.source][0]} y1={pos[e.source][1]} x2={pos[e.target][0]} y2={pos[e.target][1]}
                stroke={REL_COLOR[e.rel] || "#7f8c8d"} strokeWidth={e.rel === "seq" ? 1 : 1.6} 
                >
            <title>{e.rel}</title>
          </motion.line>
        ))}
        {graph.nodes.map((n) => (
          <motion.g key={n.id} initial={{ opacity: 0, scale: 0 }} animate={{ opacity: 1, scale: 1 }} transition={{ delay: n.id * 0.02 }} style={{ x: pos[n.id][0], y: pos[n.id][1] }}>
            <circle r={n.kind === "synset" ? 6 : 5} fill={n.kind === "synset" ? "#2e86c1" : "currentColor"} />
            <text y={-10} textAnchor="middle" fontSize="11" fill="currentColor">{n.label}</text>
          </motion.g>
        ))}
      </svg>
      <p className="legend">
        <span><i style={{ background: "currentColor" }} />Word</span>
        <span><i style={{ background: "#2e86c1" }} />Shared concept (WordNet)</span>
        <span>Grey lines: word order. Other lines: grammar relations. Hover a line to see its label.</span>
      </p>
    </div>
  );
}
