import { NavLink } from "react-router-dom";

export default function Sidebar({ phases, authRequired }) {
  const logout = () => {
    localStorage.removeItem("token");
    window.location.reload();
  };

  return (
    <nav className="sidebar">
      <NavLink to="/" className="brand">📚 LLM &amp; RAG Course</NavLink>
      <NavLink to="/" className="dash-link">📊 Progress Dashboard</NavLink>
      {authRequired && (
        <button className="logout" onClick={logout}>Log out</button>
      )}

      {phases.map((p) => (
        <div key={p.number} className="nav-phase">
          <div className="nav-phase-head">
            <span>{p.title}</span>
            {p.total_count > 0 && (
              <span className="pill">{p.done_count}/{p.total_count}</span>
            )}
          </div>
          <ul>
            {p.docs.map((d) => (
              <li key={d.slug}>
                <NavLink
                  to={`/doc/${p.number}/${d.slug}`}
                  className={({ isActive }) => (isActive ? "active" : "")}
                >
                  <span className={d.done ? "check done" : "check"}>
                    {d.done ? "✓" : d.has_activity ? "○" : "·"}
                  </span>
                  {d.title}
                </NavLink>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </nav>
  );
}
