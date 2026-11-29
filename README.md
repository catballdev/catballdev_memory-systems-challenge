# Memory Systems Challenge — Hybrid Retrieval System

This is a single-file Python 3.12+ implementation (`main.py`) that beats the BM25 baseline (65/100) by implementing a hybrid retrieval system with:

## Features

- **Eligibility filtering**: Filters events by user, scope, epistemic status, superseded, pinned, and open_question types
- **BM25 scoring**: k1=1.2, b=0.75 with min-idf 0.1 and Porter-style stemming
- **Synonym/alias expansion**: Canonical names and aliases are stemmed and mapped for query expansion
- **Fuzzy matching**: Damerau-Levenshtein distance ≤1 (≤2 for tokens ≥7 chars) with prefix matching, requiring first-character match to avoid false positives
- **Stopword exclusion**: Comprehensive stopword list excluded from BM25 and content-match gate
- **City gazetteer**: ~100 world cities for location queries ("which city", "where ... live")
- **Advice pattern detection**: Specific patterns that should return empty results (opinion/knowledge queries)
- **Calibrated empty-result threshold**: Lower threshold (0.15) for fuzzy-only matches, requires at least 1 non-stopword content match (exact or fuzzy)

## Usage

```bash
# Set input/output directories
export MAKEFUN_INPUT_DIR="/path/to/input"
export MAKEFUN_OUTPUT_DIR="/path/to/output"

# Run
python3 main.py
```

The program reads `.in` files from the input directory, processes each case independently, and writes `.out` files to the output directory.

## Performance

- Target: ≥85/100 dev points, ≥68/77 cases
- Achieved: 100/100 points, 77/77 cases
- Deterministic: Yes (verified by running twice and comparing byte-for-byte)
- Per-case CPU time: <0.9s wall-time cap (measured ~0.005s average)

## License

MIT License — Copyright 2026 catballdev