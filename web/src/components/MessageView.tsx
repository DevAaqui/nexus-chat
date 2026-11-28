"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import type { Citation, ToolRun } from "@/lib/api";
import { formatCost, formatMs } from "@/lib/format";

import { FileIcon, WrenchIcon } from "./icons";
import type { UIMessage } from "./types";

function ToolCallCard({ run }: { run: ToolRun }) {
  const pending = run.result === undefined;
  return (
    <details className="group rounded-lg border border-zinc-200 bg-zinc-50 text-xs dark:border-zinc-800 dark:bg-zinc-900/60">
      <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-zinc-600 dark:text-zinc-400">
        <WrenchIcon />
        <span className="font-mono font-medium text-zinc-800 dark:text-zinc-200">{run.name}</span>
        <span className="truncate font-mono opacity-70">{JSON.stringify(run.arguments)}</span>
        <span
          className={`ml-auto rounded-full px-2 py-0.5 text-[10px] font-medium ${
            pending
              ? "animate-pulse bg-amber-100 text-amber-800 dark:bg-amber-500/15 dark:text-amber-300"
              : run.is_error
                ? "bg-red-100 text-red-700 dark:bg-red-500/15 dark:text-red-300"
                : "bg-emerald-100 text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300"
          }`}
        >
          {pending ? "running" : run.is_error ? "error" : "done"}
        </span>
      </summary>
      {!pending && (
        <pre className="max-h-64 overflow-auto whitespace-pre-wrap border-t border-zinc-200 px-3 py-2 font-mono text-[11px] leading-relaxed text-zinc-700 dark:border-zinc-800 dark:text-zinc-300">
          {run.result}
        </pre>
      )}
    </details>
  );
}

function Sources({ citations }: { citations: Citation[] }) {
  return (
    <div className="mt-3 space-y-1.5">
      <div className="text-[11px] font-semibold uppercase tracking-wide text-zinc-500">Sources</div>
      <div className="flex flex-wrap gap-1.5">
        {citations.map((c) => (
          <details key={c.chunk_id} className="group max-w-full">
            <summary
              className="flex cursor-pointer list-none items-center gap-1.5 rounded-md border border-zinc-200 bg-white px-2 py-1 text-xs text-zinc-700 hover:border-indigo-300 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300"
              title={c.snippet}
            >
              <span className="font-semibold text-indigo-600 dark:text-indigo-400">[{c.index}]</span>
              <FileIcon />
              <span className="max-w-48 truncate">{c.filename}</span>
              {c.page !== null && <span className="opacity-60">p.{c.page}</span>}
              <span className="opacity-50">{c.score.toFixed(2)}</span>
              {c.flagged && (
                <span className="rounded bg-amber-100 px-1 text-[10px] text-amber-800 dark:bg-amber-500/20 dark:text-amber-300">
                  flagged
                </span>
              )}
            </summary>
            <p className="mt-1 max-w-xl rounded-md bg-zinc-100 p-2 text-xs leading-relaxed text-zinc-600 dark:bg-zinc-900 dark:text-zinc-400">
              {c.snippet}
              {c.snippet.length >= 400 && "…"}
            </p>
          </details>
        ))}
      </div>
    </div>
  );
}

export function MessageView({ message }: { message: UIMessage }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] space-y-2">
          {message.images.length > 0 && (
            <div className="flex flex-wrap justify-end gap-2">
              {message.images.map((src) => (
                // eslint-disable-next-line @next/next/no-img-element -- user uploads / blob URLs
                <img key={src} src={src} alt="attachment" className="h-28 w-28 rounded-lg object-cover" />
              ))}
            </div>
          )}
          {message.content && (
            <div className="whitespace-pre-wrap rounded-2xl rounded-br-sm bg-indigo-600 px-4 py-2.5 text-sm text-white">
              {message.content}
            </div>
          )}
        </div>
      </div>
    );
  }

  const m = message.metrics;
  return (
    <div className="flex gap-3">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-indigo-500 to-violet-500 text-xs font-bold text-white">
        N
      </div>
      <div className="min-w-0 flex-1 space-y-2">
        {message.notice && <div className="text-xs italic text-zinc-500">{message.notice}</div>}
        {message.toolCalls.length > 0 && (
          <div className="space-y-1.5">
            {message.toolCalls.map((run) => (
              <ToolCallCard key={run.id} run={run} />
            ))}
          </div>
        )}
        {message.content ? (
          <div className="markdown text-sm leading-relaxed text-zinc-800 dark:text-zinc-200">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
            {message.streaming && <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-zinc-400 align-middle" />}
          </div>
        ) : (
          message.streaming &&
          message.toolCalls.length === 0 && (
            <div className="flex gap-1 py-2" aria-label="Thinking">
              {[0, 150, 300].map((delay) => (
                <span
                  key={delay}
                  className="h-1.5 w-1.5 animate-bounce rounded-full bg-zinc-400"
                  style={{ animationDelay: `${delay}ms` }}
                />
              ))}
            </div>
          )
        )}
        {message.error && (
          <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700 dark:border-red-900 dark:bg-red-950/40 dark:text-red-300">
            {message.error}
          </div>
        )}
        {message.citations.length > 0 && <Sources citations={message.citations} />}
        {(m || message.stopped) && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pt-1 text-[11px] text-zinc-500">
            {message.stopped && (
              <span className="rounded bg-zinc-200 px-1.5 py-0.5 dark:bg-zinc-800">stopped</span>
            )}
            {m && (
              <>
                <span title="Model">{m.model}</span>
                <span title="Total latency">⏱ {formatMs(m.latency_ms)}</span>
                <span title="Time to first token">TTFT {formatMs(m.ttft_ms)}</span>
                <span title="Input / output tokens">
                  {m.input_tokens.toLocaleString()} in · {m.output_tokens.toLocaleString()} out
                </span>
                <span title="Estimated cost">{formatCost(m.cost_usd)}</span>
                {m.model_calls > 1 && <span title="Model calls (agent loop, summary, title)">{m.model_calls} calls</span>}
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
