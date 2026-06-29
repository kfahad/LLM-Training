import { useEffect, useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import { api } from "../api.js";
import ActivityPanel from "../components/ActivityPanel.jsx";

export default function DocPage({ onProgress }) {
  const { phase, slug } = useParams();
  const navigate = useNavigate();
  const [doc, setDoc] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    setDoc(null);
    setError(null);
    api.doc(phase, slug).then(setDoc).catch((e) => setError(e.message));
  }, [phase, slug]);

  const toggleDone = async () => {
    await api.setProgress(phase, slug, !doc.done);
    setDoc({ ...doc, done: !doc.done });
    onProgress?.();
  };

  // Rewrite cross-doc markdown links (../phase-X/slug.md) into in-app routes.
  const linkRewrite = (href) => {
    if (!href) return href;
    const m = href.match(/phase-(\d)\/([A-Za-z0-9_-]+)\.md/);
    return m ? `/doc/${m[1]}/${m[2]}` : href;
  };

  if (error) return <p className="error">Could not load doc: {error}</p>;
  if (!doc) return <p className="loading">Loading…</p>;

  return (
    <article className="doc">
      <div className="doc-head">
        <span className="crumb">{doc.phase_title}</span>
        {doc.has_activity && (
          <label className="done-toggle">
            <input type="checkbox" checked={doc.done} onChange={toggleDone} />
            Mark complete
          </label>
        )}
      </div>

      <div className="markdown">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          rehypePlugins={[rehypeHighlight]}
          components={{
            a: ({ href, children }) => {
              const to = linkRewrite(href);
              const internal = to?.startsWith("/doc/");
              return internal ? (
                <a href={to} onClick={(e) => { e.preventDefault(); navigate(to); }}>{children}</a>
              ) : (
                <a href={href} target="_blank" rel="noreferrer">{children}</a>
              );
            },
          }}
        >
          {doc.body_md}
        </ReactMarkdown>
      </div>

      {doc.has_activity && doc.activity && (
        <ActivityPanel
          key={slug}
          phase={phase}
          slug={slug}
          activity={doc.activity}
          runnable={doc.runnable}
          initialCode={doc.saved_code}
          onProgress={onProgress}
        />
      )}
    </article>
  );
}
