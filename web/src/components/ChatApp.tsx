"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import {
  api,
  ApiError,
  streamChat,
  type AppConfig,
  type ChatEvent,
  type ConversationSummary,
} from "@/lib/api";
import { fileToBase64 } from "@/lib/format";

import { Composer, type PendingImage } from "./Composer";
import { DocumentsPanel } from "./DocumentsPanel";
import { MenuIcon } from "./icons";
import { MessageView } from "./MessageView";
import { Sidebar } from "./Sidebar";
import { fromStored, type UIMessage } from "./types";

const SUGGESTIONS = [
  "Calculate (12.5 * 4) ^ 2 and explain the steps",
  "Convert 26.2 miles to km",
  "What time is it in Asia/Kolkata?",
  "Summarise my uploaded documents",
];

/** Apply one streamed event to the in-progress assistant message. */
function applyEvent(message: UIMessage, event: ChatEvent): UIMessage {
  switch (event.type) {
    case "token":
      return { ...message, content: message.content + event.text };
    case "tool_call":
      return { ...message, toolCalls: [...message.toolCalls, { id: event.id, name: event.name, arguments: event.arguments }] };
    case "tool_result":
      return {
        ...message,
        toolCalls: message.toolCalls.map((t) =>
          t.id === event.id ? { ...t, result: event.result, is_error: event.is_error } : t,
        ),
      };
    case "citations":
      return { ...message, citations: event.citations };
    case "usage": {
      const { type, ...metrics } = event;
      return { ...message, metrics };
    }
    case "memory":
      return {
        ...message,
        notice: `Memory: folded ${event.summarized_messages} older message(s) into the rolling summary (${event.window_messages} kept verbatim).`,
      };
    case "error":
      return { ...message, error: event.message };
    case "done":
      return { ...message, streaming: false, key: event.assistant_message_id ?? message.key };
    default:
      return message;
  }
}

export function ChatApp() {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<UIMessage[]>([]);
  const [title, setTitle] = useState<string>("New conversation");
  const [persona, setPersona] = useState("assistant");
  const [temperature, setTemperature] = useState(0.7);
  const [toolsEnabled, setToolsEnabled] = useState(true);
  const [streaming, setStreaming] = useState(false);
  const [docsOpen, setDocsOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [banner, setBanner] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const localIds = useRef(0);
  const bottomRef = useRef<HTMLDivElement>(null);

  const refreshConversations = useCallback(async () => {
    setConversations(await api.conversations());
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const [cfg, list] = await Promise.all([api.config(), api.conversations()]);
        setConfig(cfg);
        setConversations(list);
      } catch {
        setBanner("Can't reach the API. Is the backend running on NEXT_PUBLIC_API_URL?");
      }
    })();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: streaming ? "auto" : "smooth" });
  }, [messages, streaming]);

  const openConversation = async (id: string) => {
    if (streaming) return;
    const detail = await api.conversation(id);
    setActiveId(id);
    setTitle(detail.title);
    setPersona(detail.persona);
    setTemperature(detail.temperature);
    setMessages(detail.messages.map(fromStored));
    setSidebarOpen(false);
  };

  const newChat = () => {
    if (streaming) return;
    setActiveId(null);
    setTitle("New conversation");
    setMessages([]);
    setSidebarOpen(false);
  };

  const deleteConversation = async (id: string) => {
    await api.deleteConversation(id);
    if (id === activeId) newChat();
    await refreshConversations();
  };

  const changePersona = (id: string) => {
    setPersona(id);
    const preset = config?.personas.find((p) => p.id === id);
    if (preset) setTemperature(preset.default_temperature);
  };

  const send = async (text: string, images: PendingImage[]) => {
    setBanner(null);
    const encoded = await Promise.all(
      images.map(async (img) => ({ media_type: img.file.type, data: await fileToBase64(img.file) })),
    );
    const userMessage: UIMessage = {
      key: `local-user-${++localIds.current}`,
      role: "user",
      content: text,
      toolCalls: [],
      citations: [],
      metrics: null,
      stopped: false,
      images: images.map((i) => i.url),
    };
    const assistantKey = `local-assistant-${++localIds.current}`;
    const placeholder: UIMessage = {
      key: assistantKey,
      role: "assistant",
      content: "",
      toolCalls: [],
      citations: [],
      metrics: null,
      stopped: false,
      images: [],
      streaming: true,
    };
    setMessages((prev) => [...prev, userMessage, placeholder]);
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;
    const update = (fn: (m: UIMessage) => UIMessage) =>
      setMessages((prev) => prev.map((m) => (m.key === assistantKey || (m.streaming && m.role === "assistant") ? fn(m) : m)));

    try {
      await streamChat(
        {
          conversation_id: activeId,
          message: text,
          images: encoded,
          persona,
          temperature: config?.supports_temperature ? temperature : undefined,
          tools_enabled: toolsEnabled,
        },
        (event) => {
          if (event.type === "meta") {
            setActiveId(event.conversation_id);
            return;
          }
          if (event.type === "title") {
            setTitle(event.title);
            void refreshConversations();
            return;
          }
          update((m) => applyEvent(m, event));
        },
        controller.signal,
      );
    } catch (error) {
      if (controller.signal.aborted) {
        update((m) => ({ ...m, streaming: false, stopped: true }));
      } else {
        const message =
          error instanceof ApiError ? `${error.status}: ${error.message}` : "Connection to the API failed.";
        update((m) => ({ ...m, streaming: false, error: message }));
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
      void refreshConversations();
    }
  };

  const stop = () => abortRef.current?.abort();

  const limits = config?.limits ?? {};

  return (
    <div className="flex h-dvh overflow-hidden bg-white text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
      <div className={`fixed inset-y-0 left-0 z-20 md:static md:block ${sidebarOpen ? "block" : "hidden"}`}>
        <Sidebar
          conversations={conversations}
          activeId={activeId}
          onSelect={openConversation}
          onNew={newChat}
          onDelete={deleteConversation}
          onOpenDocuments={() => setDocsOpen(true)}
          provider={config?.provider}
          model={config?.chat_model}
        />
      </div>

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex flex-wrap items-center gap-3 border-b border-zinc-200 px-4 py-2.5 dark:border-zinc-800">
          <button
            type="button"
            className="rounded p-1 md:hidden"
            onClick={() => setSidebarOpen((o) => !o)}
            aria-label="Toggle sidebar"
          >
            <MenuIcon />
          </button>
          <h1 className="min-w-0 flex-1 truncate text-sm font-semibold">{title}</h1>
          <label className="flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-400">
            Persona
            <select
              value={persona}
              onChange={(e) => changePersona(e.target.value)}
              className="rounded-md border border-zinc-300 bg-white px-2 py-1 text-xs dark:border-zinc-700 dark:bg-zinc-900"
            >
              {config?.personas.map((p) => (
                <option key={p.id} value={p.id} title={p.description}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>
          <label
            className="flex items-center gap-2 text-xs text-zinc-600 dark:text-zinc-400"
            title={
              config?.supports_temperature === false
                ? "Current Claude models don't accept a sampling temperature; depth is tuned with effort instead."
                : "Sampling temperature"
            }
          >
            Temp
            <input
              type="range"
              min={0}
              max={1.5}
              step={0.1}
              value={temperature}
              disabled={config?.supports_temperature === false}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="w-24 accent-indigo-600 disabled:opacity-40"
            />
            <span className="w-6 tabular-nums">{config?.supports_temperature === false ? "n/a" : temperature.toFixed(1)}</span>
          </label>
          <label className="flex items-center gap-1.5 text-xs text-zinc-600 dark:text-zinc-400">
            <input
              type="checkbox"
              checked={toolsEnabled}
              onChange={(e) => setToolsEnabled(e.target.checked)}
              className="accent-indigo-600"
            />
            Tools
          </label>
        </header>

        {banner && (
          <div className="border-b border-amber-200 bg-amber-50 px-4 py-2 text-xs text-amber-800 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-300">
            {banner}
          </div>
        )}

        <div className="flex-1 overflow-y-auto">
          {messages.length === 0 ? (
            <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center gap-6 px-6 text-center">
              <div>
                <h2 className="text-2xl font-semibold tracking-tight">How can I help?</h2>
                <p className="mt-2 text-sm text-zinc-500">
                  Streaming chat with tools, document search with citations, image input and memory.
                </p>
              </div>
              <div className="grid w-full gap-2 sm:grid-cols-2">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => void send(s, [])}
                    disabled={streaming || !config}
                    className="rounded-xl border border-zinc-200 px-4 py-3 text-left text-sm text-zinc-700 hover:bg-zinc-50 disabled:opacity-50 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-zinc-900"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-6 px-4 py-6">
              {messages.map((m) => (
                <MessageView key={m.key} message={m} />
              ))}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        <Composer
          streaming={streaming}
          supportsVision={config?.supports_vision ?? false}
          maxChars={limits.max_input_chars ?? 16000}
          maxImages={limits.max_images_per_message ?? 4}
          maxImageMb={limits.max_image_mb ?? 5}
          onSend={(text, images) => void send(text, images)}
          onStop={stop}
        />
      </main>

      {docsOpen && <DocumentsPanel embedder={config?.embedder} onClose={() => setDocsOpen(false)} />}
    </div>
  );
}
