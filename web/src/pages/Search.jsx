import { useEffect, useState } from "react";
import { api, fmt } from "../api.js";
import { Checked, ResultList } from "../components/Results.jsx";

const EXAMPLES = ["oil prices fall", "India wins cricket match", "new smartphone launch", "space telescope discovers planet"];
const CATEGORIES = ["World", "Sports", "Business", "Sci/Tech"];
const ENGINES = [
  { id: "proxima", label: "Proxima" },
  { id: "compare", label: "Compare with brute force" },
  { id: "brute_force", label: "Brute force" },
];
const K = 5;

function verdict(res) {
  const { recall, speedup } = res;
  const found = Math.round(recall * K);
  const accuracy = found === K ? `Same top ${K} as the exact search` : `Found ${found} of the exact top ${K}`;
  if (speedup >= 1.05) return `${accuracy}, ${speedup.toFixed(1)}× faster.`;
  if (speedup > 0.95) return `${accuracy}, at about the same speed.`;
  return `${accuracy}. Brute force was faster this time: at this collection size it can scan everything in one step.`;
}

export default function Search() {
  const [count, setCount] = useState(null);
  const [text, setText] = useState("");
  const [engine, setEngine] = useState("compare");
  const [category, setCategory] = useState("");
  const [ef, setEf] = useState(50);
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api.stats().then((s) => setCount(s.count)).catch((e) => setError(e.message));
  }, []);

  async function run(query = text) {
    const q = query.trim();
    if (!q) return;
    setText(q);
    setBusy(true);
    setError("");
    try {
      setRes(await api.search({ text: q, k: K, ef, engine, category: category || null }));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  const proximaIds = res?.proxima && new Set(res.proxima.results.map((r) => r.id));
  const bruteIds = res?.brute_force && new Set(res.brute_force.results.map((r) => r.id));
  const both = res?.proxima && res?.brute_force;

  return (
    <>
      <div className="intro">
        <h1>Search {count ? fmt.int(count) : "the"} news headlines by meaning</h1>
        <p>
          Proxima is a vector database built from scratch. It finds the closest headlines by walking a layered
          graph, so each search compares your words with only a small share of the collection.
        </p>
      </div>

      <form
        className="querybar"
        onSubmit={(e) => {
          e.preventDefault();
          run();
        }}
      >
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Describe what you're looking for"
          aria-label="Search text"
          autoFocus
        />
        <button className="btn btn-primary" disabled={busy || !text.trim()}>
          {busy ? "Searching…" : "Search"}
        </button>
      </form>

      <div className="try">
        <span>Try</span>
        {EXAMPLES.map((ex) => (
          <button key={ex} type="button" className="chip" onClick={() => run(ex)}>
            {ex}
          </button>
        ))}
      </div>

      <div className="controls">
        <div className="control">
          <span className="label">Engine</span>
          <div className="segmented" role="group" aria-label="Engine">
            {ENGINES.map((e) => (
              <button key={e.id} type="button" aria-pressed={engine === e.id} onClick={() => setEngine(e.id)}>
                {e.label}
              </button>
            ))}
          </div>
        </div>
        <div className="control">
          <label htmlFor="cat">Topic</label>
          <select id="cat" value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="">All topics</option>
            {CATEGORIES.map((c) => (
              <option key={c}>{c}</option>
            ))}
          </select>
        </div>
        <div className="control">
          <label htmlFor="ef">Search width</label>
          <div className="range">
            <input id="ef" type="range" min="10" max="200" step="10" value={ef} onChange={(e) => setEf(+e.target.value)} disabled={engine === "brute_force"} />
            <output htmlFor="ef">{ef}</output>
          </div>
          <span className="hint">Wider is more accurate but slower</span>
        </div>
      </div>

      {error && <div className="error" style={{ marginTop: 24 }}>{error}</div>}

      {!res && !error && (
        <p className="empty">Type a sentence or pick an example. Results are matched by meaning, so the words don't have to appear in the headline.</p>
      )}

      {res && (
        <>
          <div className="summary">
            {both && <p className="verdict">{verdict(res)}</p>}
            {res.proxima && <Checked who="Proxima" stats={res.proxima.stats} />}
            {res.brute_force && <Checked who="Brute force" stats={res.brute_force.stats} brute />}
          </div>

          <div className={`columns${both ? " two" : ""}`}>
            {res.proxima && (
              <section className="column">
                <h2>Proxima</h2>
                <p className="sub">Approximate search through the graph</p>
                <ResultList results={res.proxima.results} other={bruteIds} missingLabel="Not in the exact top 5" />
              </section>
            )}
            {res.brute_force && (
              <section className="column">
                <h2>Brute force</h2>
                <p className="sub">Exact search: compares every headline</p>
                <ResultList results={res.brute_force.results} other={proximaIds} missingLabel="Missed by Proxima" />
              </section>
            )}
          </div>
          {(res.proxima?.results.length ?? res.brute_force?.results.length) === 0 && (
            <p className="empty">No headlines matched this topic.</p>
          )}
        </>
      )}
    </>
  );
}
