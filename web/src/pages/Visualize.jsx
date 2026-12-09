import { memo, useEffect, useMemo, useRef, useState } from "react";
import { api, fmt } from "../api.js";

// Each layer is drawn as a flat plane seen at an angle, stacked top to bottom.
// (u, v) are a point's PCA coordinates in [0, 1]; li is the plane's position in the stack.
const VW = 960;
const X0 = 112;
const PW = 620;
const SKEW = 212;
const PH = 132;
const GAP = 182;
const TOP = 18;

const at = (u, v, li) => [X0 + u * PW + (1 - v) * SKEW, TOP + li * GAP + v * PH];

const reduceMotion = () =>
  typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

/** Planes and the background dots. Drawn once per graph, never during animation. */
const Planes = memo(function Planes({ layers }) {
  return layers.map((layer, li) => {
    const corners = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([u, v]) => at(u, v, li).join(",")).join(" ");
    const [lx, ly] = at(0, 0.55, li);
    const base = layer.layer === 0;
    return (
      <g key={layer.layer}>
        <polygon points={corners} fill="rgba(255,255,255,0.018)" stroke="#262B33" />
        <text x={lx - 20} y={ly - 6} textAnchor="end" fill="#E6E8EB" fontSize="14" fontWeight="600">
          Layer {layer.layer}
        </text>
        <text x={lx - 20} y={ly + 13} textAnchor="end" fill="#8A919C" fontSize="12">
          {fmt.int(layer.total)} {layer.total === 1 ? "headline" : "headlines"}
        </text>
        {layer.points.map(([u, v], i) => {
          const [x, y] = at(u, v, li);
          return <circle key={i} cx={x} cy={y} r={base ? 1.3 : 1.9} fill="#4A5160" opacity={base ? 0.55 : 0.85} />;
        })}
      </g>
    );
  });
});

function buildSteps(path, layerIndex) {
  const steps = [];
  for (const seg of path) {
    const li = layerIndex.get(seg.layer);
    if (li === undefined) continue;
    seg.nodes.forEach((node, i) => steps.push({ layer: seg.layer, li, node, first: i === 0 }));
  }
  return steps;
}

function caption(steps, shown, data) {
  if (!steps.length) return { main: "", sub: "" };
  if (shown >= steps.length) {
    return {
      main: `Done. Proxima checked ${fmt.int(data.stats.distance_computations)} of ${fmt.int(data.stats.total_vectors)} headlines and returned the ${data.results.length} nearest.`,
      sub: "Amber rings mark the results. The cross marks where your query lands on the map.",
    };
  }
  const cur = steps[Math.max(0, shown - 1)];
  const onLayer = steps.slice(0, shown).filter((s) => s.layer === cur.layer).length;
  if (cur.layer > 0) {
    return {
      main: `Layer ${cur.layer}: jumping to whichever neighbour is closer to the query.`,
      sub: `${onLayer} ${onLayer === 1 ? "stop" : "stops"} on this layer. When no neighbour is closer, it drops down a layer.`,
    };
  }
  return {
    main: "Layer 0: every headline lives here, so the search widens and explores nearby neighbours.",
    sub: `${onLayer} headlines expanded so far.`,
  };
}

export default function Visualize() {
  const [graph, setGraph] = useState(null);
  const [text, setText] = useState("oil prices fall");
  const [data, setData] = useState(null);
  const [shown, setShown] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const timer = useRef(null);

  const layerIndex = useMemo(() => new Map((graph?.layers ?? []).map((l, i) => [l.layer, i])), [graph]);
  const steps = useMemo(() => (data ? buildSteps(data.path, layerIndex) : []), [data, layerIndex]);

  async function run(q = text) {
    const query = q.trim();
    if (!query) return;
    setBusy(true);
    setError("");
    try {
      const d = await api.visualize({ text: query, k: 5 });
      setData(d);
      setHover(null);
      if (reduceMotion()) {
        setShown(Infinity);
        setPlaying(false);
      } else {
        setShown(0);
        setPlaying(true);
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    api
      .graph()
      .then((g) => setGraph(g))
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    if (graph && !data) run("oil prices fall");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [graph]);

  // Animation: slow hops on the upper layers, a quick sweep on layer 0.
  useEffect(() => {
    clearTimeout(timer.current);
    if (!playing) return;
    if (shown >= steps.length) {
      setPlaying(false);
      return;
    }
    const next = steps[shown];
    const baseCount = steps.filter((s) => s.layer === 0).length || 1;
    const delay = shown === 0 ? 500 : next.layer > 0 ? 420 : next.first ? 520 : Math.max(8, Math.min(40, 2200 / baseCount));
    timer.current = setTimeout(() => setShown((s) => s + 1), delay);
    return () => clearTimeout(timer.current);
  }, [playing, shown, steps]);

  const visible = steps.slice(0, Math.min(shown, steps.length));
  const done = data && shown >= steps.length;
  const cap = data ? caption(steps, shown, data) : { main: "", sub: "" };
  const nLayers = graph?.layers.length ?? 0;
  const VH = TOP * 2 + Math.max(0, nLayers - 1) * GAP + PH;

  // Upper-layer hops as line segments, plus the dashed drops between layers.
  const segments = [];
  const drops = [];
  for (let i = 1; i < visible.length; i++) {
    const a = visible[i - 1];
    const b = visible[i];
    if (a.layer === b.layer && b.layer > 0) segments.push([a, b]);
    if (a.layer !== b.layer) drops.push([a, b]);
  }
  const current = visible[visible.length - 1];
  const q = data?.query_point;

  return (
    <>
      <div className="intro">
        <h1>Watch a search walk the graph</h1>
        <p>
          Every headline is a point, flattened from 384 dimensions to two. The upper layers hold a few headlines
          with long links between them, like highways. Layer 0 holds all of them. A search starts at the top and
          works its way down.
        </p>
      </div>

      <form
        className="querybar"
        onSubmit={(e) => {
          e.preventDefault();
          run();
        }}
      >
        <input value={text} onChange={(e) => setText(e.target.value)} aria-label="Search text" placeholder="Describe a headline" />
        <button className="btn btn-primary" disabled={busy || !text.trim() || !graph}>
          {busy ? "Searching…" : "Trace this search"}
        </button>
      </form>

      {error && <div className="error" style={{ marginTop: 24 }}>{error}</div>}

      <div className="viz-layout">
        <div className="viz-stage">
          <p className="viz-caption" aria-live="polite">
            {cap.main || (graph ? "" : "Loading the map…")}
            <span className="step">{cap.sub}</span>
          </p>

          {graph && (
            <svg viewBox={`0 0 ${VW} ${VH}`} role="img" aria-label="Layers of the HNSW graph with the search path drawn across them">
              <Planes layers={graph.layers} />

              {q &&
                graph.layers.map((l, li) => {
                  const [x, y] = at(q.x, q.y, li);
                  const strong = l.layer === 0 || (current && current.li === li);
                  return (
                    <g key={`q${li}`} stroke="#E6E8EB" strokeWidth="1.5" opacity={strong ? 1 : 0.3}>
                      <line x1={x - 6} y1={y} x2={x + 6} y2={y} />
                      <line x1={x} y1={y - 6} x2={x} y2={y + 6} />
                    </g>
                  );
                })}

              {drops.map(([a, b], i) => {
                const [x1, y1] = at(a.node.x, a.node.y, a.li);
                const [x2, y2] = at(b.node.x, b.node.y, b.li);
                return <line key={`d${i}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#E8A33D" strokeWidth="1.2" strokeDasharray="3 4" opacity="0.8" />;
              })}

              {segments.map(([a, b], i) => {
                const [x1, y1] = at(a.node.x, a.node.y, a.li);
                const [x2, y2] = at(b.node.x, b.node.y, b.li);
                return <line key={`s${i}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#E8A33D" strokeWidth="2" strokeLinecap="round" />;
              })}

              {visible.map((s, i) => {
                const [x, y] = at(s.node.x, s.node.y, s.li);
                return s.layer > 0 ? (
                  <circle key={`n${i}`} cx={x} cy={y} r="3.5" fill="#E8A33D" stroke="#0B0D10" strokeWidth="1.5" />
                ) : (
                  <circle key={`n${i}`} cx={x} cy={y} r="2.1" fill="#E8A33D" opacity="0.75" />
                );
              })}

              {current && !done && (() => {
                const [x, y] = at(current.node.x, current.node.y, current.li);
                return <circle cx={x} cy={y} r="8" fill="none" stroke="#E8A33D" strokeWidth="1.5" />;
              })()}

              {done &&
                data.results.map((r) => {
                  const li = layerIndex.get(0);
                  const [x, y] = at(r.x, r.y, li);
                  const on = hover === r.id;
                  return <circle key={`r${r.id}`} cx={x} cy={y} r={on ? 9 : 6} fill="none" stroke="#E8A33D" strokeWidth={on ? 2.5 : 2} />;
                })}
            </svg>
          )}

          {data && (
            <div className="viz-player">
              <button
                type="button"
                className="btn"
                onClick={() => {
                  if (done) setShown(0);
                  setPlaying((p) => !p || done);
                }}
              >
                {playing ? "Pause" : done ? "Replay" : "Play"}
              </button>
              <input
                type="range"
                min="0"
                max={steps.length}
                value={Math.min(shown, steps.length)}
                onChange={(e) => {
                  setPlaying(false);
                  setShown(+e.target.value);
                }}
                aria-label="Step through the search"
              />
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setPlaying(false);
                  setShown(steps.length);
                }}
                disabled={done}
              >
                Show result
              </button>
            </div>
          )}
        </div>

        <aside className="viz-side">
          {data && (
            <section>
              <h2>This search</h2>
              <dl className="facts">
                <dt>Time</dt>
                <dd>{fmt.ms(data.stats.ms)} ms</dd>
                <dt>Headlines checked</dt>
                <dd>{fmt.int(data.stats.distance_computations)}</dd>
                <dt>Share of collection</dt>
                <dd>{fmt.pct(data.stats.percent_checked)}%</dd>
                <dt>Search width (ef)</dt>
                <dd>{data.stats.ef}</dd>
              </dl>
            </section>
          )}

          {done && (
            <section>
              <h2>Nearest headlines</h2>
              <ol className="nearest">
                {data.results.map((r) => (
                  <li key={r.id} className={hover === r.id ? "on" : ""} onMouseEnter={() => setHover(r.id)} onMouseLeave={() => setHover(null)}>
                    <span className="t">{r.text}</span>
                    <span className="s">{fmt.score(r.score)}</span>
                  </li>
                ))}
              </ol>
            </section>
          )}

          <section className="legend" aria-label="Legend">
            <span><i className="gray" /> Headline on this layer</span>
            <span><i /> Hop along a link</span>
            <span><i className="dot" /> Headline the search examined</span>
            <span><i className="cross" /> Your query</span>
            <span><i className="ring" /> Result</span>
          </section>
        </aside>
      </div>

      <section className="howto">
        <div>
          <h3>Few on top, everyone below</h3>
          <p>
            Each headline gets a random level when it's added. About 1 in 16 reaches layer 1, and 1 in 256 reaches
            layer 2, so the upper layers stay small and their links span long distances.
          </p>
        </div>
        <div>
          <h3>Greedy steps down</h3>
          <p>
            On each upper layer the search keeps moving to whichever neighbour is closer to the query. When none is
            closer, it drops to the same headline one layer down and carries on.
          </p>
        </div>
        <div>
          <h3>A wider look at the bottom</h3>
          <p>
            Layer 0 links every headline to its nearest neighbours. The search keeps a shortlist of the best{" "}
            <span className="num">ef</span> candidates and expands them until nothing closer turns up.
          </p>
        </div>
      </section>
    </>
  );
}
