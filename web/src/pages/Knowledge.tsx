import { useCallback, useEffect, useRef, useState } from "react";
import { api, Doc, formatBytes } from "../api";

interface Props {
  spaceId: string;
  onAskAbout: (documentId: string, filename: string) => void;
}

const PENDING = new Set(["uploaded", "parsing", "indexing"]);

export default function Knowledge({ spaceId, onAskAbout }: Props) {
  const [documents, setDocuments] = useState<Doc[]>([]);
  const [over, setOver] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      const body = await api.listDocuments(spaceId);
      setDocuments(body.documents);
      return body.documents;
    } catch (e) {
      setError((e as Error).message);
      return [];
    }
  }, [spaceId]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  // Indexing runs in the background, so poll while anything is still working.
  useEffect(() => {
    if (!documents.some((d) => PENDING.has(d.status))) return;
    const timer = setTimeout(refresh, 1000);
    return () => clearTimeout(timer);
  }, [documents, refresh]);

  async function upload(files: FileList | File[]) {
    setBusy(true);
    setError("");
    const messages: string[] = [];
    for (const file of Array.from(files)) {
      try {
        const body = await api.uploadDocument(file, spaceId);
        if (body.reused_existing_index) {
          messages.push(`${file.name}: already indexed, skipped`);
        }
      } catch (e) {
        messages.push(`${file.name}: ${(e as Error).message}`);
      }
    }
    setError(messages.join(" | "));
    setBusy(false);
    refresh();
  }

  async function remove(document: Doc) {
    if (!confirm(`Delete ${document.original_name} and its index?`)) return;
    await api.deleteDocument(document.id);
    refresh();
  }

  async function reindex(document: Doc) {
    await api.reindexDocument(document.id);
    refresh();
  }

  return (
    <div>
      <div
        className={`dropzone ${over ? "over" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          upload(e.dataTransfer.files);
        }}
        onClick={() => fileInput.current?.click()}
      >
        {busy ? "Uploading..." : "Drop files here, or click to choose"}
        <div className="muted" style={{ fontSize: 12, marginTop: 6 }}>
          PDF, Markdown, TXT, DOCX and source files (.java .py .ts .yml .json .sql ...)
        </div>
        <input
          ref={fileInput}
          type="file"
          multiple
          style={{ display: "none" }}
          onChange={(e) => e.target.files && upload(e.target.files)}
        />
      </div>

      {error && (
        <p className="error" style={{ marginTop: 12 }}>
          {error}
        </p>
      )}

      <div className="panel" style={{ marginTop: 16 }}>
        {documents.length === 0 ? (
          <p className="muted" style={{ margin: 0 }}>
            No documents in this space yet.
          </p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Document</th>
                <th>Status</th>
                <th>Chunks</th>
                <th>Size</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {documents.map((document) => (
                <tr key={document.id}>
                  <td>
                    <div>{document.original_name}</div>
                    {document.error && <div className="error">{document.error}</div>}
                    {document.page_count ? (
                      <div className="muted" style={{ fontSize: 12 }}>
                        {document.page_count} pages
                      </div>
                    ) : null}
                  </td>
                  <td>
                    <span className={`status ${document.status}`}>{document.status}</span>
                  </td>
                  <td className="mono">{document.chunk_count}</td>
                  <td className="mono">{formatBytes(document.size_bytes)}</td>
                  <td>
                    <div className="row">
                      {document.status === "ready" && (
                        <button onClick={() => onAskAbout(document.id, document.original_name)}>
                          Ask
                        </button>
                      )}
                      <button onClick={() => reindex(document)}>Re-index</button>
                      <button onClick={() => remove(document)}>Delete</button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
