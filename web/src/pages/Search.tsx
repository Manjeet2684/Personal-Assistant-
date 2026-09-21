import { FormEvent, useState } from "react";
import { api, SearchResult } from "../api";

interface Props {
  spaceId: string;
  allSpaces: boolean;
}

export default function Search({ spaceId, allSpaces }: Props) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchResult[] | null>(null);
  const [tookMs, setTookMs] = useState(0);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function run(event: FormEvent) {
    event.preventDefault();
    if (!query.trim()) return;
    setBusy(true);
    setError("");
    try {
      const body = await api.search(query, allSpaces ? undefined : spaceId);
      setResults(body.results);
      setTookMs(body.took_ms);
    } catch (e) {
      setError((e as Error).message);
    }
    setBusy(false);
  }

  return (
    <div>
      <form onSubmit={run} className="row">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="RedisRateLimiter, application.yml, circuit breaker threshold..."
        />
        <button disabled={busy}>{busy ? "..." : "Search"}</button>
      </form>
      <p className="muted" style={{ fontSize: 12 }}>
        Direct retrieval. No LLM call, no data leaves this machine.
      </p>

      {error && <p className="error">{error}</p>}

      {results && (
        <div className="panel">
          <p className="muted" style={{ marginTop: 0, fontSize: 12 }}>
            {results.length} result{results.length === 1 ? "" : "s"} in {tookMs} ms
          </p>
          {results.length === 0 && <p className="muted">Nothing matched in the indexed sources.</p>}
          {results.map((result) => (
            <div className="result" key={result.chunk_id}>
              <div className="row" style={{ justifyContent: "space-between" }}>
                <span className="locator">{result.locator}</span>
                <span className="muted mono">
                  score {result.score.toFixed(4)}
                  {result.cosine !== null ? ` · cos ${result.cosine.toFixed(2)}` : ""}
                </span>
              </div>
              <div style={{ marginTop: 6 }}>{result.snippet}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
