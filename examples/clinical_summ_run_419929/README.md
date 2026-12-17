# Clinical_SUMM run sample

This bundle contains a sample from the locally saved Clinical_SUMM run. The
upstream dataset README describes its clinical notes as anonymized. The sample
omits the dataset document ID. Its `2026-01-01` event dates are mock dates
assigned by this project's data loader, not source-record dates.

- `wtts.txt` is copied from the cached WTTS record, with only its document ID
  omitted.
- `predictions.json` contains the selected questions copied from the saved
  `outputs` prediction file.
- `ground_truth.json` contains the corresponding labels from the local
  development annotations.
- `retrieval.json` records top-2 retrieval for these questions, recomputed from
  the cached WTTS using this project's `BAAI/bge-small-en` embedder and current
  retrieval/reranking implementation. Retrieval scores were not saved in the
  original run output. Reranking uses `target_time=0.8`, `alpha=0.6`,
  `beta=0.3`, and `gamma=0.3`, as in the pipeline.

These are real run and annotation values, not synthetic examples. Predictions
are model outputs and are not clinical advice or ground truth.
