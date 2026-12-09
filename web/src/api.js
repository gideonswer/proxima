// Small wrapper around fetch so every page handles errors the same way.

export class ApiError extends Error {}

async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
  } catch {
    throw new ApiError(
      "Can't reach the Proxima server. Start it with: uvicorn server.main:app --reload"
    );
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d) => d.msg).join("; ");
    } catch {
      /* keep the status text */
    }
    throw new ApiError(detail);
  }
  return res.json();
}

export const api = {
  stats: () => request("/api/stats"),
  search: (body) => request("/api/search", { method: "POST", body: JSON.stringify(body) }),
  graph: () => request("/api/graph"),
  visualize: (body) => request("/api/visualize", { method: "POST", body: JSON.stringify(body) }),
  benchmark: () => request("/api/benchmark"),
};

export const fmt = {
  int: (n) => Number(n).toLocaleString("en-US"),
  ms: (n) => (n < 10 ? n.toFixed(1) : Math.round(n).toString()),
  pct: (n) => (n < 1 ? n.toFixed(2) : n < 10 ? n.toFixed(1) : Math.round(n).toString()),
  score: (n) => n.toFixed(3),
};
