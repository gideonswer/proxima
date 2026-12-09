import { useEffect, useMemo, useState } from "react";
import { api, fmt } from "../api.js";

const SERIES = {
  proxima: { name: "Proxima", color: "var(--series-proxima)" },
  faiss_hnsw: { name: "FAISS HNSW (C++)", color: "var(--series-faiss)" },
};

const W = 720, H = 380, M = { l: 64, r: 24, t: 20, b: 56 };

function niceMax(v) {
  const p = 10 ** Math.floor(Math.log10(v));
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((x) => x >= v);
}

function Chart({ engines }) {
  const [tip, setTip] = useState(null);

  const lines = Object.entries(SERIES)
    .filter(([key]) => engines[key])
    .map(([key, s]) => ({ key, ...s, pts: [...engines[key].curve].sort((a, b) => a.recall - b.recall) }));
  const brute = engines.brute_force?.curve?.[0];

  const all = [...lines.flatMap((l) => l.pts), ...(brute ? [brute] : [])];
  const xMin = Math.max(0, Math.floor((Math.min(...all.map((p) => p.recall)) - 0.01) * 50) / 50);
  const yMax = niceMax(Math.max(...all.map((p) => p.qps)) * 1.08);
  const x = (r) => M.l + ((r - xMin) / (1 - xMin)) * (W - M.l - M.r);
  const y = (q) => H - M.b - (q / yMax) * (H - M.t - M.b);

  const xStep = 1 - xMin > 0.15 ? 0.05 : 0.02;
  const xTicks = [];
  for (let t = Math.ceil(xMin / xStep) * xStep; t <= 1.0001; t += xStep) xTicks.push(+t.toFixed(2));
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * yMax);

  const show = (p, name, color) => setTip({ left: (x(p.recall) / W) * 100, top: (y(p.qps) / H) * 100, p, name, color });

  return (
    <div className="chart">
      <div className="chart-legend">
        {lines.map((l) => (
          <span key={l.key}><i style={{ background: l.color }} /> {l.name}</span>
        ))}
        {brute && <span><i style={{ background: "var(--text)", width: 8, height: 8, transform: "rotate(45deg)" }} /> Brute force (exact)</span>}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Recall against queries per second for each engine" onMouseLeave={() => setTip(null)}>
        <g className="grid">
          {yTicks.map((t) => <line key={t} x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} />)}
        </g>
        <g className="axis">
          {yTicks.map((t) => <text key={t} x={M.l - 10} y={y(t) + 4} textAnchor="end">{fmt.int(Math.round(t))}</text>)}
          {xTicks.map((t) => <text key={t} x={x(t)} y={H - M.b + 20} textAnchor="middle">{t.toFixed(2)}</text>)}
          <line x1={M.l} x2={W - M.r} y1={H - M.b} y2={H - M.b} stroke="var(--line-strong)" />
        </g>
        <text className="axis-title" x={(M.l + W - M.r) / 2} y={H - 10} textAnchor="middle">
          Recall@10: share of the true 10 nearest that were found
        </text>
        <text className="axis-title" transform={`translate(16 ${(M.t + H - M.b) / 2}) rotate(-90)`} textAnchor="middle">
          Searches per second
        </text>

        {lines.map((l) => (
          <g key={l.key}>
            <polyline points={l.pts.map((p) => `${x(p.recall)},${y(p.qps)}`).join(" ")} fill="none" stroke={l.color} strokeWidth="2" strokeLinejoin="round" />
            {l.pts.map((p) => (
              <circle key={p.ef} cx={x(p.recall)} cy={y(p.qps)} r="4.5" fill={l.color} stroke="var(--panel)" strokeWidth="2" />
            ))}
            <text className="series-label" x={x(l.pts[0].recall) + 8} y={y(l.pts[0].qps) - 12}>{l.name.split(" ")[0]}</text>
          </g>
        ))}
        {brute && (
          <g>
            <rect x={x(brute.recall) - 5} y={y(brute.qps) - 5} width="10" height="10" fill="var(--text)" transform={`rotate(45 ${x(brute.recall)} ${y(brute.qps)})`} />
            <text className="series-label" x={x(brute.recall) - 12} y={y(brute.qps) - 12} textAnchor="end">Brute force</text>
          </g>
        )}

        {/* Hover targets, larger than the marks */}
        {lines.flatMap((l) =>
          l.pts.map((p) => (
            <circle key={`${l.key}${p.ef}`} cx={x(p.recall)} cy={y(p.qps)} r="13" fill="transparent"
              onMouseEnter={() => show(p, l.name, l.color)} />
          ))
        )}
        {brute && <circle cx={x(brute.recall)} cy={y(brute.qps)} r="13" fill="transparent" onMouseEnter={() => show(brute, "Brute force", "var(--text)")} />}
      </svg>

      {tip && (
        <div className="tooltip" style={{ left: `${tip.left}%`, top: `${tip.top}%` }}>
          <b>{tip.name}</b>
          {tip.p.ef != null && <div className="row"><span>Search width (ef)</span><span>{tip.p.ef}</span></div>}
          <div className="row"><span>Recall@10</span><span>{tip.p.recall.toFixed(3)}</span></div>
          <div className="row"><span>Searches/s</span><span>{fmt.int(Math.round(tip.p.qps))}</span></div>
          {tip.p.avg_distance_computations != null && (
            <div className="row"><span>Vectors checked</span><span>{fmt.int(tip.p.avg_distance_computations)}</span></div>
          )}
        </div>
      )}
    </div>
  );
}

export default function Benchmarks() {
  const [b, setB] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api.benchmark().then(setB).catch((e) => setError(e.message));
  }, []);

  const rows = useMemo(() => {
    if (!b) return [];
    const out = [];
    for (const [key, eng] of Object.entries(b.engines)) {
      const name = SERIES[key]?.name ?? "Brute force";
      for (const p of eng.curve) out.push({ name, ...p, checks: key === "brute_force" ? b.n : p.avg_distance_computations });
    }
    return out;
  }, [b]);

  if (error) return <div className="error">{error}</div>;
  if (!b) return <p className="muted">Loading benchmark…</p>;

  const prox = b.engines.proxima?.curve ?? [];
  const brute = b.engines.brute_force?.curve?.[0];
  const faiss = b.engines.faiss_hnsw?.curve;
  const good = prox.find((p) => p.recall >= 0.95) ?? prox[prox.length - 1];
  const fGood = faiss?.find((p) => p.ef === good?.ef);

  return (
    <>
      <div className="intro">
        <h1>How Proxima compares</h1>
        <p>
          Every vector database trades accuracy for speed. Each point is one setting of the search width:
          further right means more of the true nearest neighbours found, higher means more searches per second.
        </p>
      </div>

      <div className="bench-grid">
        <div>
          <Chart engines={b.engines} />
          <div className="takeaways" style={{ marginTop: 28 }}>
            {good && (
              <p>
                <strong>Proxima at width {good.ef}</strong> finds {(good.recall * 100).toFixed(1)}% of the true nearest
                neighbours at <span className="num">{fmt.int(Math.round(good.qps))}</span> searches per second, while
                checking about <span className="num">{fmt.int(good.avg_distance_computations)}</span> of{" "}
                <span className="num">{fmt.int(b.n)}</span> vectors.
              </p>
            )}
            {brute && (
              <p>
                <strong>Brute force</strong> is always exact because it checks every vector, at{" "}
                <span className="num">{fmt.int(Math.round(brute.qps))}</span> searches per second. Its cost grows with the
                collection, while Proxima's grows roughly with the logarithm, so the gap widens as data grows.
              </p>
            )}
            {fGood ? (
              <p>
                <strong>FAISS</strong>, Meta's C++ library, reaches {(fGood.recall * 100).toFixed(1)}% at the same width,
                about {(fGood.qps / good.qps).toFixed(0)}× faster. Matching recall shows the graph is built correctly;
                the speed gap is Python against hand-tuned C++.
              </p>
            ) : (
              <p className="muted">FAISS wasn't installed on the machine that ran this benchmark, so it isn't shown here.</p>
            )}
          </div>
        </div>

        <aside>
          <h2 style={{ fontSize: 15, marginBottom: 12 }}>Setup</h2>
          <dl className="facts">
            <dt>Data</dt><dd style={{ fontFamily: "var(--sans)" }}>{b.dataset === "embeddings.npy" ? "AG News headlines" : b.dataset}</dd>
            <dt>Vectors</dt><dd>{fmt.int(b.n)}</dd>
            <dt>Dimensions</dt><dd>{b.dim}</dd>
            <dt>Test queries</dt><dd>{fmt.int(b.queries)}</dd>
            <dt>k</dt><dd>{b.k}</dd>
            <dt>Links per node (M)</dt><dd>{b.M}</dd>
            <dt>Build width</dt><dd>{b.ef_construction}</dd>
            {b.engines.proxima && <><dt>Proxima build</dt><dd>{b.engines.proxima.build_seconds} s</dd></>}
          </dl>
          <p className="hint" style={{ marginTop: 14 }}>Single thread, one query at a time. {b.machine}</p>
        </aside>
      </div>

      <details>
        <summary>Show the numbers as a table</summary>
        <table className="data">
          <thead>
            <tr><th>Engine</th><th className="n">Width (ef)</th><th className="n">Recall@10</th><th className="n">Searches/s</th><th className="n">Vectors checked</th></tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td>{r.name}</td>
                <td className="n">{r.ef ?? "–"}</td>
                <td className="n">{r.recall.toFixed(3)}</td>
                <td className="n">{fmt.int(Math.round(r.qps))}</td>
                <td className="n">{r.checks != null ? fmt.int(r.checks) : "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </>
  );
}
