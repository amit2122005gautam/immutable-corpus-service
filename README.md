# Immutable Leakage-Safe Training Corpus Service

Deterministic JSONL corpus service providing `POST /build-corpus` endpoint to canonicalize, split, deduplicate, and verify training data without leakage.

## API Endpoint
- `POST /build-corpus`: Build training corpus, filter duplicates and out-of-window rows, detect train contamination via Jaccard similarity, and output SHA-256 digests.
- `GET /`: Health check endpoint.
