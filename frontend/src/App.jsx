import { useState, useEffect } from "react";
import {
  Upload,
  FileText,
  Send,
  ShieldCheck,
  Clock,
  Sparkles,
  BookOpen,
  AlertCircle,
  Loader2,
  Filter,
} from "lucide-react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState(null);

  const [question, setQuestion] = useState("");
  const [sourceFilter, setSourceFilter] = useState("");
  const [topK, setTopK] = useState(4);
  const [querying, setQuerying] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const fetchDocuments = async () => {
    try {
      const res = await fetch(`${API_BASE}/documents`);
      if (res.ok) {
        const data = await res.json();
        setDocuments(data);
      }
    } catch {
      // Backend may still be booting
    }
  };

  useEffect(() => {
    fetchDocuments();
  }, []);

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!selectedFile) return;

    setUploading(true);
    setUploadStatus(null);
    setError(null);

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const res = await fetch(`${API_BASE}/ingest`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");

      setUploadStatus(
        `Indexed "${data.filename}" (${data.total_chunks} semantic chunks)`
      );
      setSelectedFile(null);
      e.target.reset();
      await fetchDocuments();
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleQuery = async (e) => {
    e.preventDefault();
    if (!question.trim()) return;

    setQuerying(true);
    setError(null);
    setResult(null);

    try {
      const res = await fetch(`${API_BASE}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: question.trim(),
          top_k: Number(topK),
          source_filter: sourceFilter || null,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Query failed");

      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setQuerying(false);
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <ShieldCheck size={26} className="brand-icon" />
          <div>
            <h1>Enterprise Document Q&A</h1>
            <p>Hybrid Retrieval (Dense + BM25) • Cross-Encoder Re-Ranking • Grounded Citations</p>
          </div>
        </div>
        <span className="badge">RAG Pipeline v1.0</span>
      </header>

      <main className="layout">
        <aside className="sidebar">
          <section className="card">
            <h2>
              <Upload size={18} /> Ingest Document
            </h2>
            <p className="muted">Supported: PDF, DOCX, TXT, MD</p>
            <form onSubmit={handleUpload} className="upload-form">
              <input
                type="file"
                accept=".pdf,.docx,.txt,.md"
                onChange={(e) => setSelectedFile(e.target.files[0])}
              />
              <button
                type="submit"
                className="btn-primary"
                disabled={!selectedFile || uploading}
              >
                {uploading ? (
                  <>
                    <Loader2 size={16} className="spin" /> Indexing...
                  </>
                ) : (
                  "Upload & Index"
                )}
              </button>
            </form>
            {uploadStatus && <div className="success-box">{uploadStatus}</div>}
          </section>

          <section className="card">
            <h2>
              <BookOpen size={18} /> Knowledge Base ({documents.length})
            </h2>
            {documents.length === 0 ? (
              <p className="muted">No documents indexed yet.</p>
            ) : (
              <ul className="doc-list">
                {documents.map((doc) => (
                  <li key={doc.filename} className="doc-item">
                    <div className="doc-name">
                      <FileText size={15} />
                      <span>{doc.filename}</span>
                    </div>
                    <span className="chunk-pill">{doc.chunk_count} chunks</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </aside>

        <section className="workspace">
          <form onSubmit={handleQuery} className="card query-card">
            <div className="controls-row">
              <div className="control-group">
                <label>
                  <Filter size={14} /> Document Filter
                </label>
                <select
                  value={sourceFilter}
                  onChange={(e) => setSourceFilter(e.target.value)}
                >
                  <option value="">All Indexed Documents</option>
                  {documents.map((doc) => (
                    <option key={doc.filename} value={doc.filename}>
                      {doc.filename}
                    </option>
                  ))}
                </select>
              </div>

              <div className="control-group small">
                <label>Top-K Context</label>
                <input
                  type="number"
                  min={1}
                  max={10}
                  value={topK}
                  onChange={(e) => setTopK(e.target.value)}
                />
              </div>
            </div>

            <div className="ask-row">
              <input
                type="text"
                placeholder="Ask a question grounded in your enterprise documents..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
              />
              <button
                type="submit"
                className="btn-primary"
                disabled={querying || !question.trim()}
              >
                {querying ? (
                  <Loader2 size={18} className="spin" />
                ) : (
                  <>
                    <Send size={16} /> Ask
                  </>
                )}
              </button>
            </div>
          </form>

          {error && (
            <div className="error-box">
              <AlertCircle size={18} />
              <span>{error}</span>
            </div>
          )}

          {result && (
            <div className="results-stack">
              <article className="card answer-card">
                <div className="answer-header">
                  <h2>
                    <Sparkles size={18} /> Grounded Response
                  </h2>
                  <span className="latency-badge">
                    <Clock size={14} /> {result.latency_ms} ms
                  </span>
                </div>
                <div className="answer-body">{result.answer}</div>
              </article>

              <section className="card">
                <h2>Retrieved & Re-Ranked Citations ({result.citations.length})</h2>
                {result.citations.length === 0 ? (
                  <p className="muted">No supporting chunks retrieved.</p>
                ) : (
                  <div className="citations-grid">
                    {result.citations.map((c, idx) => (
                      <div key={c.chunk_id} className="citation-card">
                        <div className="citation-meta">
                          <strong>
                            #{idx + 1} • {c.source} (Page {c.page})
                          </strong>
                          <span className="score-pill">
                            Cross-Encoder Score: {c.rerank_score}
                          </span>
                        </div>
                        <p className="snippet">"{c.snippet}"</p>
                      </div>
                    ))}
                  </div>
                )}
              </section>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
