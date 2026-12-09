import { useEffect, useState } from "react";
import Search from "./pages/Search.jsx";
import Visualize from "./pages/Visualize.jsx";
import Benchmarks from "./pages/Benchmarks.jsx";

const PAGES = [
  { path: "/", label: "Search", component: Search },
  { path: "/how-it-searches", label: "How it searches", component: Visualize },
  { path: "/benchmarks", label: "Benchmarks", component: Benchmarks },
];

function currentPath() {
  const p = window.location.hash.replace(/^#/, "") || "/";
  return PAGES.some((x) => x.path === p) ? p : "/";
}

export function Logo({ size = 24 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <line x1="12" y1="19" x2="22" y2="10" stroke="#4A5160" strokeWidth="2" strokeLinecap="round" />
      <circle cx="22" cy="10" r="3" fill="#8A919C" />
      <circle cx="12" cy="19" r="5.5" fill="#E8A33D" />
    </svg>
  );
}

export default function App() {
  const [path, setPath] = useState(currentPath);

  useEffect(() => {
    const onHash = () => {
      setPath(currentPath());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const Page = PAGES.find((p) => p.path === path).component;

  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="#/" aria-label="Proxima home">
            <Logo />
            <span>Proxima</span>
          </a>
          <nav className="nav" aria-label="Main">
            {PAGES.map((p) => (
              <a key={p.path} href={`#${p.path}`} aria-current={p.path === path ? "page" : undefined}>
                {p.label}
              </a>
            ))}
          </nav>
          <a className="source" href="https://github.com/gideonswer/proxima" target="_blank" rel="noreferrer">
            Source on GitHub
          </a>
        </div>
      </header>

      <main>
        <Page />
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <span>
            Built by <a href="https://www.linkedin.com/in/gideon-zion-swer-89a84a292" target="_blank" rel="noreferrer">Gideon Zion Swer</a>
          </span>
          <span className="links">
            <a href="https://www.linkedin.com/in/gideon-zion-swer-89a84a292" target="_blank" rel="noreferrer">LinkedIn</a>
            <a href="https://github.com/gideonswer" target="_blank" rel="noreferrer">GitHub</a>
            <a href="/docs">API docs</a>
          </span>
        </div>
      </footer>
    </div>
  );
}
