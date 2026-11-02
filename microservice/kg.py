"""Cross-lingual knowledge graph fusion:
syntactic edges (Universal Dependencies via Stanza) + semantic nodes (WordNet synsets via
Open Multilingual WordNet). Synset nodes are language independent, so a Spanish and an English
sentence about the same concept share graph nodes."""
import re
import torch

UD = ["nsubj", "obj", "iobj", "csubj", "ccomp", "xcomp", "obl", "vocative", "expl", "dislocated",
      "advcl", "advmod", "discourse", "aux", "cop", "mark", "nmod", "appos", "nummod", "acl", "amod",
      "det", "clf", "case", "conj", "cc", "fixed", "flat", "compound", "list", "parataxis", "orphan",
      "goeswith", "reparandum", "punct", "root", "dep"]
RELS = ["seq", "has_synset"] + UD
REL2ID = {r: i for i, r in enumerate(RELS)}
N_BASE = len(RELS)
N_REL = 2 * N_BASE                      # forward + inverse relation ids
WN_LANG = {"en": "eng", "es": "spa", "fr": "fra", "ar": "arb"}   # OMW has no German
WN_POS = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
MAX_TOKENS, MAX_NODES = 40, 70
_stanza = {}


def ensure_wordnet():
    import nltk
    for pkg in ("wordnet", "omw-1.4"):
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass


def _pipeline(lang):
    if lang not in _stanza:
        try:
            import stanza  # downloads the language model on first use
            _stanza[lang] = stanza.Pipeline(lang, processors="tokenize,pos,lemma,depparse", verbose=False)
        except Exception:
            _stanza[lang] = None
    return _stanza[lang]


def _synset(lemma, upos, lang):
    code = WN_LANG.get(lang)
    if not code or upos not in WN_POS:
        return None
    try:
        from nltk.corpus import wordnet as wn
        ss = wn.synsets(lemma, pos=WN_POS[upos], lang=code)
        return ss[0] if ss else None
    except Exception:
        return None


def build_graph(text, lang, encoder):
    nodes, edges, synsets = [], [], {}

    def add_edge(s, d, rel):
        edges.append((s, d, REL2ID[rel]))
        edges.append((d, s, REL2ID[rel] + N_BASE))

    nlp = _pipeline(lang)
    doc = None
    if nlp is not None:
        try:
            doc = nlp(text)
        except Exception:
            doc = None

    if doc is not None and doc.sentences:
        for sent in doc.sentences:
            base = len(nodes)
            words = sent.words[:MAX_TOKENS]
            for w in words:
                nodes.append({"label": (w.lemma or w.text), "kind": "token"})
            for k, w in enumerate(words):
                if k > 0:
                    add_edge(base + k - 1, base + k, "seq")
                if 0 < w.head <= len(words):
                    rel = (w.deprel or "dep").split(":")[0]
                    add_edge(base + w.head - 1, base + k, rel if rel in REL2ID else "dep")
            for k, w in enumerate(words):
                if len(nodes) >= MAX_NODES:
                    break
                ss = _synset(w.lemma or w.text, w.upos, lang)
                if ss is None:
                    continue
                if ss.name() not in synsets:
                    synsets[ss.name()] = len(nodes)
                    nodes.append({"label": ss.name().split(".")[0].replace("_", " "), "kind": "synset"})
                add_edge(base + k, synsets[ss.name()], "has_synset")
    else:  # fallback: plain tokens in sequence
        toks = re.findall(r"\w+", text.lower())[:MAX_TOKENS] or ["empty"]
        for k, t in enumerate(toks):
            nodes.append({"label": t, "kind": "token"})
            if k:
                add_edge(k - 1, k, "seq")
    if not nodes:
        nodes.append({"label": text[:20] or "empty", "kind": "token"})

    x = encoder.encode([n["label"] for n in nodes], convert_to_tensor=True,
                       normalize_embeddings=True, show_progress_bar=False).detach().clone().cpu()
    if edges:
        ei = torch.tensor([[e[0] for e in edges], [e[1] for e in edges]], dtype=torch.long)
        et = torch.tensor([e[2] for e in edges], dtype=torch.long)
    else:
        ei, et = torch.zeros((2, 0), dtype=torch.long), torch.zeros(0, dtype=torch.long)
    viz = {"nodes": [{"id": i, **n} for i, n in enumerate(nodes)],
           "edges": [{"source": s, "target": d, "rel": RELS[r]} for s, d, r in edges if r < N_BASE]}
    return x, ei, et, viz
