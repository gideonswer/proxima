import { fmt } from "../api.js";

/** A bar showing how much of the collection a search had to look at. */
export function Checked({ who, stats, brute = false }) {
  const pct = stats.percent_checked;
  return (
    <div className="checked">
      <div className="checked-head">
        <span>
          <span className="who">{who}</span>{" "}
          <span className="what">
            checked <span className="num">{fmt.int(stats.distance_computations)}</span> of{" "}
            <span className="num">{fmt.int(stats.total_vectors)}</span> headlines ({fmt.pct(pct)}%)
          </span>
        </span>
        <span className="num">{fmt.ms(stats.ms)} ms</span>
      </div>
      <div className={`track${brute ? " brute" : ""}`} role="img" aria-label={`${fmt.pct(pct)} percent checked`}>
        <div style={{ width: `${Math.min(100, pct)}%` }} />
      </div>
    </div>
  );
}

/** Ranked results. `other` is the set of ids the other engine found, to flag differences. */
export function ResultList({ results, other, missingLabel }) {
  return (
    <ol className="results">
      {results.map((r, i) => (
        <li key={r.id}>
          <span className="rank">{i + 1}</span>
          <span className="text">{r.text ?? `Item ${r.id}`}</span>
          <span className="score" title="Cosine similarity: 1 means identical meaning">
            {fmt.score(r.score)}
            <small>similarity</small>
          </span>
          <span className="meta">
            {r.category && <span>{r.category}</span>}
            {other && !other.has(r.id) && <span className="flag">{missingLabel}</span>}
          </span>
        </li>
      ))}
    </ol>
  );
}
