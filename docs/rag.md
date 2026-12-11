# Retrieval-augmented generation

`forge index` splits documents into chunks of about 900 characters on paragraph
boundaries, repeating a short paragraph across the boundary as overlap so facts
are not cut in half.

## Sparse retrieval with BM25

BM25 scores a chunk by how often query terms appear in it, weighted by inverse
document frequency so rare words count more, and normalized by chunk length with
the parameters k1 = 1.5 and b = 0.75. It is excellent at exact keywords such as
function names and error codes.

## Dense retrieval with embeddings

Each chunk is also turned into a vector. Forge defaults to a feature-hashing
embedder over words and character trigrams that needs no model download. Pass
`--ollama-embeddings` to use nomic-embed-text through Ollama for true semantic
similarity. Search ranks chunks by cosine similarity to the query vector.

## Hybrid search with Reciprocal Rank Fusion

Hybrid mode merges both rankings with Reciprocal Rank Fusion: each chunk gets
1 / (60 + rank) from every ranking it appears in. RRF ignores raw score scales,
which differ wildly between BM25 and cosine, so it needs no tuning.
`forge eval-rag` measures recall@k and mean reciprocal rank (MRR) for all three modes.
