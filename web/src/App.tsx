import { useEffect, useState } from "react";
import { api, Space } from "./api";
import Chat from "./pages/Chat";
import Knowledge from "./pages/Knowledge";
import Search from "./pages/Search";

type Tab = "knowledge" | "search" | "chat";

const ALL = "__all__";

export default function App() {
  const [spaces, setSpaces] = useState<Space[]>([]);
  const [activeSpace, setActiveSpace] = useState<string>("");
  const [tab, setTab] = useState<Tab>("knowledge");
  const [focusDocument, setFocusDocument] = useState<{ id: string; name: string } | null>(null);
  const [llmConfigured, setLlmConfigured] = useState(true);

  async function loadSpaces(select?: string) {
    const body = await api.listSpaces();
    setSpaces(body.spaces);
    setActiveSpace((current) => select ?? current ?? body.default_space_id ?? "");
    if (!select && !activeSpace) setActiveSpace(body.default_space_id);
  }

  useEffect(() => {
    loadSpaces();
    api
      .ready()
      .then((r) => setLlmConfigured(Boolean(r.llm_configured)))
      .catch(() => setLlmConfigured(true));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function addSpace() {
    const name = prompt("Name for the new knowledge space");
    if (!name?.trim()) return;
    try {
      const space = await api.createSpace(name.trim());
      await loadSpaces(space.id);
    } catch (e) {
      alert((e as Error).message);
    }
  }

  const allSpaces = activeSpace === ALL;
  const effectiveSpace = allSpaces ? spaces[0]?.id ?? "" : activeSpace;

  return (
    <div className="app">
      <header>
        <h1>PERSONAL ASSISTANT</h1>
        <div className="subtitle">
          Local-first knowledge assistant. Your files stay on this machine; only retrieved
          passages are sent to the LLM when you use Chat.
        </div>
      </header>

      <nav className="tabs">
        {(["knowledge", "search", "chat"] as Tab[]).map((name) => (
          <button
            key={name}
            className={tab === name ? "active" : ""}
            onClick={() => setTab(name)}
          >
            {name[0].toUpperCase() + name.slice(1)}
          </button>
        ))}
      </nav>

      <div className="spaces">
        <span className="muted" style={{ fontSize: 12 }}>
          Knowledge spaces
        </span>
        {spaces.map((space) => (
          <button
            key={space.id}
            className={`chip ${activeSpace === space.id ? "active" : ""}`}
            onClick={() => setActiveSpace(space.id)}
          >
            {space.name}
            {space.document_count ? ` (${space.document_count})` : ""}
          </button>
        ))}
        {tab !== "knowledge" && (
          <button
            className={`chip ${allSpaces ? "active" : ""}`}
            onClick={() => setActiveSpace(ALL)}
          >
            All
          </button>
        )}
        <button className="chip" onClick={addSpace}>
          +
        </button>
      </div>

      {!llmConfigured && tab === "chat" && (
        <div className="banner">
          No LLM API key is configured, so Chat will fail. Set <code>OPENAI_API_KEY</code> in
          your <code>.env</code> and restart. Search works without a key.
        </div>
      )}

      {tab === "knowledge" && effectiveSpace && (
        <Knowledge
          spaceId={effectiveSpace}
          onAskAbout={(id, name) => {
            setFocusDocument({ id, name });
            setTab("chat");
          }}
        />
      )}
      {tab === "search" && <Search spaceId={effectiveSpace} allSpaces={allSpaces} />}
      {tab === "chat" && (
        <Chat
          spaceId={effectiveSpace}
          allSpaces={allSpaces}
          focusDocument={focusDocument}
          onClearFocus={() => setFocusDocument(null)}
        />
      )}
    </div>
  );
}
