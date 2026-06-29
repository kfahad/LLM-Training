import { useEffect, useRef, useState } from "react";
import CodeMirror from "@uiw/react-codemirror";
import { python } from "@codemirror/lang-python";
import { api } from "../api.js";
import Output from "./Output.jsx";

export default function ActivityPanel({ phase, slug, activity, runnable, initialCode, onProgress }) {
  const [code, setCode] = useState(initialCode || activity.stub_code || "");
  const [result, setResult] = useState(null);
  const [running, setRunning] = useState(false);
  const [saved, setSaved] = useState("saved");
  const [copied, setCopied] = useState(false);
  const saveTimer = useRef(null);

  useEffect(() => {
    setCode(initialCode || activity.stub_code || "");
    setResult(null);
    setCopied(false);
  }, [slug]);

  const onChange = (val) => {
    setCode(val);
    setSaved("saving…");
    clearTimeout(saveTimer.current);
    saveTimer.current = setTimeout(() => {
      api.saveCode(phase, slug, val).then(() => setSaved("saved")).catch(() => setSaved("save failed"));
    }, 700);
  };

  const run = async () => {
    setRunning(true);
    setResult(null);
    try {
      setResult(await api.run(code));
    } catch (e) {
      setResult({ stdout: "", stderr: String(e), images: [], timed_out: false, duration_ms: 0, exit_code: null });
    } finally {
      setRunning(false);
    }
  };

  const openColab = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 5000);
    } catch {
      /* clipboard may be blocked; Colab still opens */
    }
    window.open("https://colab.research.google.com/#create=true", "_blank", "noopener");
  };

  const reset = () => onChange(activity.stub_code || "");

  return (
    <section className="activity">
      <h2>🛠️ Practice Activity</h2>
      {activity.goal && <p className="goal"><strong>Goal:</strong> {activity.goal}</p>}
      {activity.task && <p><strong>Build it yourself:</strong> {activity.task}</p>}
      {activity.done_when && <p className="done-when"><strong>Done when:</strong> {activity.done_when}</p>}
      {activity.stretch && <p className="stretch"><strong>Stretch:</strong> {activity.stretch}</p>}

      {!runnable && (
        <div className="colab-banner">
          This exercise needs libraries or hardware (PyTorch, a live API, a GPU…) that
          aren’t in the in-browser sandbox. Build it in <strong>Google Colab</strong> instead —
          the button below copies your code and opens a fresh notebook.
        </div>
      )}

      <div className="editor-bar">
        {runnable && (
          <button className="run" onClick={run} disabled={running}>▶ Run</button>
        )}
        <button className="colab" onClick={openColab}>📋 Copy &amp; open Colab ↗</button>
        <button className="ghost" onClick={reset}>Reset to stub</button>
        <span className="save-state">{copied ? "code copied — paste into the first Colab cell" : saved}</span>
        {activity.stub_path && <span className="stub-path">{activity.stub_path}</span>}
      </div>

      <CodeMirror
        value={code}
        height="340px"
        theme="dark"
        extensions={[python()]}
        onChange={onChange}
      />

      {runnable ? (
        <p className="run-note">
          Runs server-side in an isolated sandbox (numpy / pandas / matplotlib;
          ~12s &amp; 768&nbsp;MB cap, no network).
        </p>
      ) : (
        <p className="run-note">Read-only here — use the Colab button to run it.</p>
      )}

      <Output result={result} running={running} />
    </section>
  );
}
