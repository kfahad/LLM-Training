const tok = () => localStorage.getItem("token") || "";
const authHeaders = () => (tok() ? { Authorization: `Bearer ${tok()}` } : {});
const jsonHeaders = () => ({ "Content-Type": "application/json", ...authHeaders() });

const handle = async (r) => {
  if (r.status === 401) {
    localStorage.removeItem("token");
    window.dispatchEvent(new Event("auth-required"));
    throw new Error("unauthorized");
  }
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
};

const get = (url) => fetch(url, { headers: authHeaders() }).then(handle);
const send = (url, method, body) =>
  fetch(url, { method, headers: jsonHeaders(), body: JSON.stringify(body) }).then(handle);

export const api = {
  authStatus: () => fetch("/api/auth/status").then((r) => r.json()),
  login: (password) =>
    fetch("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password }),
    }).then((r) => {
      if (!r.ok) throw new Error("Incorrect password");
      return r.json();
    }),

  phases: () => get("/api/phases"),
  doc: (phase, slug) => get(`/api/docs/${phase}/${slug}`),
  setProgress: (phase, slug, done) => send(`/api/progress/${phase}/${slug}`, "PUT", { done }),
  saveCode: (phase, slug, code) => send(`/api/code/${phase}/${slug}`, "PUT", { code }),
  run: (code) => send("/api/run", "POST", { code }),
  getNote: (phase) => get(`/api/notes/${phase}`),
  setNote: (phase, content) => send(`/api/notes/${phase}`, "PUT", { content }),
  dashboard: () => get("/api/dashboard"),
};
