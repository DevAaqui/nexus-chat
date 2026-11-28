import type { Citation, Metrics, StoredMessage, ToolRun } from "@/lib/api";
import { api } from "@/lib/api";

/** A message as rendered by the UI (persisted or still streaming). */
export interface UIMessage {
  key: string;
  role: "user" | "assistant";
  content: string;
  toolCalls: ToolRun[];
  citations: Citation[];
  metrics: Metrics | null;
  stopped: boolean;
  /** Image URLs (object URLs while composing, attachment URLs once stored). */
  images: string[];
  streaming?: boolean;
  error?: string;
  notice?: string;
}

export function fromStored(message: StoredMessage): UIMessage {
  return {
    key: message.id,
    role: message.role,
    content: message.content,
    toolCalls: message.tool_calls,
    citations: message.citations,
    metrics: message.metrics,
    stopped: message.stopped,
    images: message.attachment_ids.map(api.attachmentUrl),
  };
}
