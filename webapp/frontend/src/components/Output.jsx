export default function Output({ result, running }) {
  if (running) return <div className="output running">Running…</div>;
  if (!result) return null;

  return (
    <div className="output">
      <div className="output-meta">
        {result.timed_out ? "⏱ timed out" : `exit ${result.exit_code}`} ·{" "}
        {result.duration_ms} ms
      </div>
      {result.stdout && (
        <>
          <div className="output-label">stdout</div>
          <pre className="stdout">{result.stdout}</pre>
        </>
      )}
      {result.stderr && (
        <>
          <div className="output-label err">stderr</div>
          <pre className="stderr">{result.stderr}</pre>
        </>
      )}
      {result.images?.length > 0 && (
        <>
          <div className="output-label">plots</div>
          <div className="plots">
            {result.images.map((b64, i) => (
              <img key={i} src={`data:image/png;base64,${b64}`} alt={`figure ${i}`} />
            ))}
          </div>
        </>
      )}
      {!result.stdout && !result.stderr && !result.images?.length && (
        <pre className="stdout muted">(no output)</pre>
      )}
    </div>
  );
}
