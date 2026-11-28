"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { api, type DocumentInfo, type MetricsSummary } from "@/lib/api";
import { formatBytes, formatCost, formatMs } from "@/lib/format";

import { CloseIcon, FileIcon, TrashIcon } from "./icons";

const ACCEPT = ".pdf,.txt,.md,.markdown";

export function DocumentsPanel({ embedder, onClose }: { embedder: string | undefined; onClose: () => void }) {
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [metrics, setMetrics] = useState<MetricsSummary | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [docs, summary] = await Promise.all([api.documents(), api.metrics()]);
      setDocuments(docs);
      setMetrics(summary);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    // Initial load when the panel opens.
    // eslint-disable-next-line react-hooks/set-state-in-effect -- fetching on mount
    void refresh();
  }, [refresh]);

  const upload = async (files: Iterable<File>) => {
    setUploading(true);
    setError(null);
    try {
      for (const file of files) await api.uploadDocument(file);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
      void refresh();
    }
  };

  return (
    <div className="fixed inset-0 z-30 flex justify-end bg-black/20" onClick={onClose}>
      <div
        className="flex h-full w-full max-w-md flex-col bg-white shadow-xl dark:bg-zinc-950"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label="Documents and usage"
      >
        <div className="flex items-center justify-between border-b border-zinc-200 px-5 py-4 dark:border-zinc-800">
          <div>
            <h2 className="text-sm font-semibold">Knowledge base</h2>
            <p className="text-xs text-zinc-500">
              Embedder: <span className="font-mono">{embedder ?? "…"}</span>
            </p>
          </div>
          <button type="button" onClick={onClose} className="rounded p-1 hover:bg-zinc-100 dark:hover:bg-zinc-800" aria-label="Close">
            <CloseIcon />
          </button>
        </div>

        <div className="flex-1 space-y-5 overflow-y-auto p-5">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              void upload(Array.from(e.dataTransfer.files));
            }}
            onClick={() => inputRef.current?.click()}
            className={`cursor-pointer rounded-xl border-2 border-dashed p-6 text-center text-sm transition ${
              dragging
                ? "border-indigo-400 bg-indigo-50 dark:bg-indigo-500/10"
                : "border-zinc-300 hover:border-zinc-400 dark:border-zinc-700"
            }`}
          >
            <p className="font-medium">{uploading ? "Indexing…" : "Drop PDF, TXT or MD files"}</p>
            <p className="mt-1 text-xs text-zinc-500">or click to browse. The assistant searches them with the search_documents tool.</p>
            <input
              ref={inputRef}
              type="file"
              accept={ACCEPT}
              multiple
              hidden
              onChange={(e) => {
                void upload(Array.from(e.target.files ?? []));
                e.target.value = "";
              }}
            />
          </div>
          {error && <p className="rounded-lg bg-red-50 px-3 py-2 text-xs text-red-700 dark:bg-red-950/40 dark:text-red-300">{error}</p>}

          <ul className="space-y-2">
            {documents.map((doc) => (
              <li
                key={doc.id}
                className="flex items-center gap-3 rounded-lg border border-zinc-200 px-3 py-2 text-sm dark:border-zinc-800"
              >
                <FileIcon />
                <div className="min-w-0 flex-1">
                  <div className="truncate">{doc.filename}</div>
                  <div className="text-[11px] text-zinc-500">
                    {formatBytes(doc.size_bytes)} · {doc.num_chunks} chunks
                    {!doc.searchable && (
                      <span className="ml-1 text-amber-600" title={`Indexed with ${doc.embedder}; re-upload to search`}>
                        · different embedder
                      </span>
                    )}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={async () => {
                    await api.deleteDocument(doc.id);
                    void refresh();
                  }}
                  className="rounded p-1 text-zinc-400 hover:text-red-600"
                  aria-label={`Delete ${doc.filename}`}
                >
                  <TrashIcon />
                </button>
              </li>
            ))}
            {documents.length === 0 && <li className="text-xs text-zinc-500">No documents uploaded yet.</li>}
          </ul>

          <section>
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-zinc-500">Usage (recent requests)</h3>
            {metrics ? (
              <dl className="grid grid-cols-2 gap-2 text-sm">
                {[
                  ["Requests", `${metrics.requests}${metrics.errors ? ` (${metrics.errors} failed)` : ""}`],
                  ["Est. cost", formatCost(metrics.cost_usd)],
                  ["Input tokens", metrics.input_tokens.toLocaleString()],
                  ["Output tokens", metrics.output_tokens.toLocaleString()],
                  ["Avg latency", formatMs(metrics.avg_latency_ms && Math.round(metrics.avg_latency_ms))],
                  ["p95 latency", formatMs(metrics.p95_latency_ms)],
                  ["Avg TTFT", formatMs(metrics.avg_ttft_ms && Math.round(metrics.avg_ttft_ms))],
                ].map(([label, value]) => (
                  <div key={label} className="rounded-lg bg-zinc-50 px-3 py-2 dark:bg-zinc-900">
                    <dt className="text-[11px] text-zinc-500">{label}</dt>
                    <dd className="font-medium tabular-nums">{value}</dd>
                  </div>
                ))}
              </dl>
            ) : (
              <p className="text-xs text-zinc-500">Loading…</p>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
