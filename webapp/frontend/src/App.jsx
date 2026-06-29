import { useCallback, useEffect, useState } from "react";
import { Routes, Route, Navigate } from "react-router-dom";
import { api } from "./api.js";
import Sidebar from "./components/Sidebar.jsx";
import DocPage from "./pages/DocPage.jsx";
import Dashboard from "./pages/Dashboard.jsx";
import Login from "./pages/Login.jsx";

export default function App() {
  const [phases, setPhases] = useState([]);
  const [error, setError] = useState(null);
  const [authRequired, setAuthRequired] = useState(false);
  const [authed, setAuthed] = useState(true);

  const reload = useCallback(() => {
    api.phases().then(setPhases).catch((e) => setError(e.message));
  }, []);

  // Determine whether a login is needed.
  useEffect(() => {
    api.authStatus().then((s) => {
      setAuthRequired(s.auth_required);
      const ok = !s.auth_required || !!localStorage.getItem("token");
      setAuthed(ok);
      if (ok) reload();
    });
  }, [reload]);

  // Any 401 from the API bumps us back to the login screen.
  useEffect(() => {
    const onAuth = () => setAuthed(false);
    window.addEventListener("auth-required", onAuth);
    return () => window.removeEventListener("auth-required", onAuth);
  }, []);

  if (authRequired && !authed) {
    return <Login onLogin={() => { setAuthed(true); reload(); }} />;
  }

  const firstDoc = phases[0]?.docs?.[0];

  return (
    <div className="layout">
      <Sidebar phases={phases} authRequired={authRequired} />
      <main className="content">
        {error && <p className="error">Backend error: {error}. Is the API up?</p>}
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/doc/:phase/:slug" element={<DocPage onProgress={reload} />} />
          {firstDoc && (
            <Route
              path="/start"
              element={<Navigate to={`/doc/${phases[0].number}/${firstDoc.slug}`} replace />}
            />
          )}
        </Routes>
      </main>
    </div>
  );
}
