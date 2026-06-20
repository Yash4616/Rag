export interface RetrievedChunk {
  chunk_id: number
  score: number
  doc_id: string
  source_path: string
  chunk_index: number
  text: string
}

export interface QueryResponse {
  question: string
  answer: string
  refused: boolean
  citations: number[]
  chunks: RetrievedChunk[]
}

const API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

export async function askQuestion(question: string, topK?: number): Promise<QueryResponse> {
  const res = await fetch(`${API_URL}/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, top_k: topK ?? null }),
  })
  if (!res.ok) {
    throw new Error(`API ${res.status}: ${await res.text()}`)
  }
  return (await res.json()) as QueryResponse
}
