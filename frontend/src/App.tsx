import { type FormEvent, useEffect, useState } from 'react'

import { askQuestion, type QueryResponse } from './api'

function renderAnswer(answer: string) {
  // Highlight [#id] citation tokens inline.
  return answer.split(/(\[#\d+\])/g).map((part, i) =>
    /^\[#\d+\]$/.test(part) ? (
      <span key={i} className="cite">
        {part}
      </span>
    ) : (
      <span key={i}>{part}</span>
    ),
  )
}

export default function App() {
  const [question, setQuestion] = useState('')
  const [resp, setResp] = useState<QueryResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function runQuery(q: string) {
    if (!q.trim() || loading) return
    setLoading(true)
    setError(null)
    setResp(null)
    try {
      setResp(await askQuestion(q))
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }

  async function onAsk(e: FormEvent) {
    e.preventDefault()
    await runQuery(question)
  }

  // Deep-link demos: /?q=... auto-fills and submits on load.
  useEffect(() => {
    const q = new URLSearchParams(window.location.search).get('q')
    if (q) {
      setQuestion(q)
      void runQuery(q)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return (
    <div className="app">
      <header>
        <h1>Local RAG</h1>
        <p className="sub">bge-m3 · pgvector · BM25 + RRF + rerank · qwen2.5 — 100% local</p>
      </header>

      <form onSubmit={onAsk} className="ask">
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question about the indexed documents…"
          autoFocus
        />
        <button type="submit" disabled={loading}>
          {loading ? 'Thinking…' : 'Ask'}
        </button>
      </form>

      {error && <div className="error">{error}</div>}

      {resp && (
        <div className="result">
          <section className={`answer${resp.refused ? ' refused' : ''}`}>
            <h2>
              Answer {resp.refused && <span className="badge">refused</span>}
            </h2>
            <p>{renderAnswer(resp.answer)}</p>
            {resp.citations.length > 0 && (
              <p className="citations">
                Cited chunks: {resp.citations.map((c) => `#${c}`).join(', ')}
              </p>
            )}
          </section>

          <section className="chunks">
            <h2>Retrieved context ({resp.chunks.length})</h2>
            {resp.chunks.map((c) => (
              <div
                key={c.chunk_id}
                className={`chunk${resp.citations.includes(c.chunk_id) ? ' cited' : ''}`}
              >
                <div className="chunk-head">
                  <span className="cid">#{c.chunk_id}</span>
                  <span className="doc">{c.doc_id}</span>
                  <span className="score">score {c.score.toFixed(3)}</span>
                </div>
                <p className="chunk-text">{c.text}</p>
              </div>
            ))}
          </section>
        </div>
      )}
    </div>
  )
}
