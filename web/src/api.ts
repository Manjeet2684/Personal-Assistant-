export type DocumentStatus = "uploaded" | "parsing" | "indexing" | "ready" | "failed";

export interface Space {
  id: string;
  name: string;
  created_at: string;
  document_count?: number;
}

export interface Doc {
  id: string;
  space_id: string;
  original_name: string;
  ext: string;
  size_bytes: number;
  status: DocumentStatus;
  error: string | null;
  page_count: number | null;
  chunk_count: number;
  created_at: string;
  indexed_at: string | null;
}

export interface SourceRef {
  document_id: string;
  chunk_id: string;
  filename: string;
  locator: string;
  snippet: string;
  page_start: number | null;
  heading_path: string | null;
  start_line: number | null;
  end_line: number | null;
  symbol_name: string | null;
}

export interface SearchResult {
  chunk_id: string;
  document_id: string;
  filename: string;
  locator: string;
  snippet: string;
  score: number;
  cosine: number | null;
  coverage: number;
  source_kind: string;
  language: string | null;
}

export interface ChatResponse {
  request_id: string;
  conversation_id: string;
  evidence_status: "grounded" | "insufficient";
  rewritten_query: string | null;
  answer: string;
  sources: SourceRef[];
  timings_ms: Record<string, number>;
  usage: Record<string, number>;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  const text = await response.text();
  const body = text ? JSON.parse(text) : {};
  if (!response.ok) {
    throw new Error(body.error || `Request failed (${response.status})`);
  }
  return body as T;
}

export const api = {
  ready: () => call<Record<string, unknown>>("/ready"),

  listSpaces: () =>
    call<{ spaces: Space[]; default_space_id: string }>("/api/spaces"),

  createSpace: (name: string) =>
    call<Space>("/api/spaces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),

  deleteSpace: (id: string) => call(`/api/spaces/${id}`, { method: "DELETE" }),

  listDocuments: (spaceId?: string) =>
    call<{ documents: Doc[] }>(
      "/api/documents" + (spaceId ? `?space_id=${encodeURIComponent(spaceId)}` : ""),
    ),

  uploadDocument: (file: File, spaceId: string) => {
    const form = new FormData();
    form.append("file", file);
    form.append("space_id", spaceId);
    return call<{ document: Doc; reused_existing_index: boolean }>("/api/documents", {
      method: "POST",
      body: form,
    });
  },

  deleteDocument: (id: string) => call(`/api/documents/${id}`, { method: "DELETE" }),

  reindexDocument: (id: string) =>
    call(`/api/documents/${id}/reindex`, { method: "POST" }),

  search: (q: string, spaceId?: string, documentIds?: string[]) =>
    call<{ results: SearchResult[]; took_ms: number }>("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ q, space_id: spaceId ?? null, document_ids: documentIds ?? null, k: 10 }),
    }),

  chat: (
    message: string,
    conversationId: string | null,
    spaceId?: string,
    documentIds?: string[],
  ) =>
    call<ChatResponse>("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        conversation_id: conversationId,
        space_id: spaceId ?? null,
        document_ids: documentIds ?? null,
      }),
    }),
};

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
