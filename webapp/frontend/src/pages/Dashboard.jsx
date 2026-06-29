import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";

function Bar({ done, total }) {
  const pct = total ? Math.round((done / total) * 100) : 0;
  return (
    <div className="bar">
      <div className="fill" style={{ width: `${pct}%` }} />
    </div>
  );
}

function PhaseNote({ phase, initial }) {
  const [val, setVal] = useState(initial || "");
  const [state, setState] = useState("saved");
  const timer = useRef(null);
  const onChange = (e) => {
    setVal(e.target.value);
    setState("saving…");
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      api.setNote(phase, e.target.value).then(() => setState("saved")).catch(() => setState("failed"));
    }, 700);
  };
  return (
    <div className="note-box">
      <textarea
        value={val}
        onChange={onChange}
        placeholder="Journal — what you built, what broke, what you learned…"
      />
      <span className="save-state">{state}</span>
    </div>
  );
}

export default function Dashboard() {
  const [data, setData] = useState(null);

  useEffect(() => { api.dashboard().then(setData); }, []);
  if (!data) return <p className="loading">Loading dashboard…</p>;

  const pct = data.overall_total ? Math.round((data.overall_done / data.overall_total) * 100) : 0;

  return (
    <div className="dashboard">
      <h1>📊 Progress Dashboard</h1>
      <div className="overall">
        <div className="overall-head">
          <strong>Overall</strong>
          <span>{data.overall_done} / {data.overall_total} activities · {pct}%</span>
        </div>
        <Bar done={data.overall_done} total={data.overall_total} />
      </div>

      {data.phases.map((p) => (
        <div key={p.number} className="phase-card">
          <div className="phase-head">
            <h3>{p.title}</h3>
            <span>{p.done}/{p.total}</span>
          </div>
          <Bar done={p.done} total={p.total} />
          <PhaseNote phase={p.number} initial={p.note} />
        </div>
      ))}
    </div>
  );
}
