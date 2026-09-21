import { FormEvent, useEffect, useRef, useState } from "react";
import { api, SourceRef } from "../api";

interface Turn {
  role: "user" | "assistant";
  content: string;
  sources?: SourceRef[];
  insufficient?: boolean;
  timings?: Record<string, number>;
}

interface Props {
  spaceId: string;
  allSpaces: boolean;
  focusDocument: { id: string; name: string } | null;
  onClearFocus: () => void;
}

export default function Chat({ spaceId, allSpaces, focusDocument, onClearFocus }: Props) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [message, setMessage] = useState("");
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns]);

  async function send(event: FormEvent) {
    event.preventDefault();
    const question = message.trim();
    if (!question || busy) return;

    setTurns((t) => [...t, { role: "user", content: question }]);
    setMessage("");
    setBusy(true);
    setError("");

    try {
      const body = await api.chat(
        question,
        conversationId,
        allSpaces ? undefined : spaceId,
        focusDocument ? [focusDocument.id] : undefined,
      );
      setConversationId(body.conversation_id);
      setTurns((t) => [
        ...t,
        {
          role: "assistant",
          content: body.answer,
          sources: body.sources,
          insufficient: body.evidence_status === "insufficient",
          timings: body.timings_ms,
        },
      ]);
    } catch (e) {
      setError((e as Error).message);
    }
    setBusy(false);
  }

  function reset() {
    setTurns([]);
    setConversationId(null);
    setError("");
  }

  return (
    <div>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
        <span className="muted" style={{ fontSize: 12 }}>
          {focusDocument ? (
            <>
              Asking about <strong>{focusDocument.name}</strong>{" "}
              <button onClick={onClearFocus} style={{ padding: "2px 8px", marginLeft: 6 }}>
                clear
              </button>
            </>
          ) : allSpaces ? (
            "Searching across all knowledge spaces"
          ) : (
            "Searching the selected knowledge space"
          )}
        </span>
        {turns.length > 0 && <button onClick={reset}>New conversation</button>}
      </div>

      <div className="messages">
        {turns.length === 0 && (
          <p className="muted">
            Ask something about your indexed documents. Answers come only from retrieved
            sources; if there is no evidence, the assistant says so.
          </p>
        )}
        {turns.map((turn, index) => (
          <div
            className={`message ${turn.insufficient ? "insufficient" : ""}`}
            key={index}
          >
            <div className="role">{turn.role === "user" ? "You" : "Assistant"}</div>
            <div className="body">{turn.content}</div>
            {turn.sources && turn.sources.length > 0 && (
              <div className="sources">
                <div className="muted" style={{ fontSize: 12, marginBottom: 6 }}>
                  Sources
                </div>
                {turn.sources.map((source) => (
                  <div className="source" key={source.chunk_id}>
                    <div className="locator mono">{source.locator}</div>
                    <div className="muted" style={{ fontSize: 12 }}>
                      {source.snippet}
                    </div>
                  </div>
                ))}
              </div>
            )}
            {turn.timings && (
              <div className="muted mono" style={{ fontSize: 11, marginTop: 6 }}>
                retrieve {turn.timings.retrieve} ms · llm {turn.timings.llm} ms
              </div>
            )}
          </div>
        ))}
        <div ref={bottom} />
      </div>

      {error && <p className="error">{error}</p>}

      <form onSubmit={send} className="composer">
        <textarea
          value={message}
          onChange={(e) => setMessage(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) send(e as unknown as FormEvent);
          }}
          placeholder="Where is JWT validation implemented?"
        />
        <button disabled={busy}>{busy ? "..." : "Ask"}</button>
      </form>
    </div>
  );
}
