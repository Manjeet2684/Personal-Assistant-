# Retrieval evaluation

`dataset.json` is a frozen set of questions over the `samples/` corpus. It
measures **retrieval**, not answer wording: if the right evidence never reaches
the model, the answer cannot be right, and that is the part worth measuring
deterministically.

Run it:

```powershell
python scripts/eval_retrieval.py          # active embedding model
python scripts/eval_retrieval.py --fake   # offline, deterministic
```

## Items

Each item is either answerable or deliberately not.

```json
{
  "id": "circuit-open",
  "question": "What happens when the circuit breaker opens?",
  "expected_files": ["architecture.md"],
  "must_hit": true
}
```

- `must_hit: true` — at least one `expected_files` entry must appear in the
  top-k retrieved chunks.
- `must_hit: false` — no answer exists in the corpus, so the evidence gate must
  refuse.

## Metrics

| Metric | Meaning |
| --- | --- |
| hit@k | fraction of answerable questions where an expected file is in the top k |
| hit@3 | same, restricted to the top 3 (ranking quality, not just recall) |
| source recall | mean fraction of the expected files that were retrieved |
| refusal rate | fraction of unanswerable questions the gate refuses |

The script exits non-zero if hit@8 drops below `--min-hit` (default 0.8) or if
any unanswerable question slips past the gate.

## Keeping it honest

Do not edit a question because the system fails it. Either fix retrieval or
record the failure. The set is small so it can stay frozen; it is a regression
guard, not a benchmark.
