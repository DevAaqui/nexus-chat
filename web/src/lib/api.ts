/** Typed client for the Nexus Chat FastAPI backend. */

import { readSSE } from "./sse";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export interface Persona {
  id: string;
  name: string;
  description: string;
  default_temperature: number;
}

export interface AppConfig {
  provider: string;
  chat_model: string;
  fast_model: string;
  supports_temperature: boolean;
  supports_vision: boolean;
  embedder: string;
  tools: string[];
  personas: Persona[];
  limits: Record<string, number>;
}

export interface ConversationSummary {
  id: string;
  title: string;
  tags: string[];
  persona: string;
  temperature: number;
  summary: string;
  summarized_count: number;
  created_at: string;
  updated_at: string;
}

export interface ToolRun {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  result?: string;
  is_error?: boolean;
}

export interface Citation {
  index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page: number | null;
  score: number;
  snippet: string;
  flagged: boolean;
}

export interface Metrics {
  provider: string;
  model: string;
  latency_ms: number;
  ttft_ms: number | null;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number | null;
  tool_calls: number;
  model_calls: number;
}

export interface StoredMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  tool_calls: ToolRun[];
  citations: Citation[];
  metrics: Metrics | null;
  stopped: boolean;
  attachment_ids: string[];
  created_at: string;
}

export interface ConversationDetail extends ConversationSummary {
  messages: StoredMessage[];
}

export interface DocumentInfo {
  id: string;
  filename: string;
  media_type: string;
  size_bytes: number;
  num_chunks: number;
  embedder: string;
  searchable: boolean;
  created_at: string;
}

export interface MetricsSummary {
  requests: number;
  errors: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  avg_latency_ms: number | null;
  p95_latency_ms: number | null;
  avg_ttft_ms: number | null;
}

export interface ChatRequestBody {
  conversation_id: string | null;
  message: string;
  images: { media_type: string; data: string }[];
  persona?: string;
  temperature?: number;
  tools_enabled: boolean;
}

/** Discriminated union of every SSE event the backend emits. */
export type ChatEvent =
  | { type: "meta"; conversation_id: string; user_message_id: string; provider: string; model: string }
  | { type: "memory"; summarized_messages: number; total_summarized: number; window_messages: number }
  | { type: "token"; text: string }
  | { type: "tool_call"; id: string; name: string; arguments: Record<string, unknown> }
  | ({ type: "tool_result" } & Required<ToolRun>)
  | { type: "citations"; citations: Citation[] }
  | ({ type: "usage" } & Metrics)
  | { type: "title"; title: string; tags: string[] }
  | { type: "error"; message: string }
  | { type: "done"; assistant_message_id: string | null };

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_URL}${path}`, init);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(response.status, detail);
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

const json = (body: unknown): RequestInit => ({
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  config: () => request<AppConfig>("/api/config"),
  conversations: () => request<ConversationSummary[]>("/api/conversations"),
  conversation: (id: string) => request<ConversationDetail>(`/api/conversations/${id}`),
  updateConversation: (id: string, patch: Partial<Pick<ConversationSummary, "title" | "persona" | "temperature">>) =>
    request<ConversationSummary>(`/api/conversations/${id}`, { method: "PATCH", ...json(patch) }),
  deleteConversation: (id: string) => request<void>(`/api/conversations/${id}`, { method: "DELETE" }),
  documents: () => request<DocumentInfo[]>("/api/documents"),
  uploadDocument: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<DocumentInfo>("/api/documents", { method: "POST", body: form });
  },
  deleteDocument: (id: string) => request<void>(`/api/documents/${id}`, { method: "DELETE" }),
  metrics: () => request<MetricsSummary>("/api/metrics/summary"),
  attachmentUrl: (id: string) => `${API_URL}/api/attachments/${id}`,
};

/**
 * POST a chat message and dispatch each streamed event. Abort `signal` to stop generation:
 * the server notices the closed connection and saves the partial reply.
 */
export async function streamChat(
  body: ChatRequestBody,
  onEvent: (event: ChatEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_URL}/api/chat`, {
    method: "POST",
    signal,
    ...json(body),
  });
  if (!response.ok || !response.body) {
    let detail = response.statusText;
    try {
      detail = (await response.json()).detail ?? detail;
    } catch {
      /* ignore */
    }
    throw new ApiError(response.status, typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  await readSSE(response.body, ({ event, data }) => {
    onEvent({ type: event, ...JSON.parse(data) } as ChatEvent);
  });
}
