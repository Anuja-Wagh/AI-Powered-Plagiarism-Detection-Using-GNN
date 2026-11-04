Reference corpora for plagiarism detection (read by microservice/indexer; nothing is bundled).

Layout (any depth):
  Wikipedia/wikipedia.en.jsonl.gz       {"text": "...", "title": "...", "url": "..."}
  PAN11/pan11.en.jsonl.gz
  Europarl/europarl.de.txt              one sentence per line
  OPUS/opus.fr.txt
  JRC-Acquis/jrc-acquis.es.txt
  ResearchAbstracts/abstracts.en.jsonl.gz
  demo.en.txt                           flat files work too: <Source>.<lang>.txt

The folder name is the "source" shown in reports; the "<name>.<lang>" suffix is the language
(detected automatically when missing).

Create these files from raw downloads with:   python -m scripts.prepare_datasets --help
Index them (incremental, resumable):          python -m scripts.build_index
Docker:  docker compose run --rm gnn python -m scripts.build_index
