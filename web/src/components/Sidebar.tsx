"use client";

import type { ConversationSummary } from "@/lib/api";

import { FileIcon, PlusIcon, TrashIcon } from "./icons";

interface SidebarProps {
  conversations: ConversationSummary[];
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
  onOpenDocuments: () => void;
  provider: string | undefined;
  model: string | undefined;
}

export function Sidebar({
  conversations,
  activeId,
  onSelect,
  onNew,
  onDelete,
  onOpenDocuments,
  provider,
  model,
}: SidebarProps) {
  return (
    <aside className="flex h-full w-72 shrink-0 flex-col border-r border-zinc-200 bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-950">
      <div className="flex items-center gap-2 px-4 pb-3 pt-4">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-500 text-sm font-bold text-white">
          N
        </div>
        <div>
          <div className="text-sm font-semibold">Nexus Chat</div>
          <div className="text-[11px] text-zinc-500" title="Active provider / chat model">
            {provider ? `${provider} · ${model}` : "connecting…"}
          </div>
        </div>
      </div>
      <div className="px-3">
        <button
          type="button"
          onClick={onNew}
          className="flex w-full items-center gap-2 rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm font-medium hover:bg-zinc-100 dark:border-zinc-700 dark:bg-zinc-900 dark:hover:bg-zinc-800"
        >
          <PlusIcon /> New chat
        </button>
      </div>
      <nav className="mt-3 flex-1 space-y-0.5 overflow-y-auto px-2" aria-label="Conversations">
        {conversations.length === 0 && <p className="px-3 py-2 text-xs text-zinc-500">No conversations yet.</p>}
        {conversations.map((c) => (
          <div
            key={c.id}
            className={`group flex items-start gap-1 rounded-lg px-3 py-2 ${
              c.id === activeId ? "bg-zinc-200/80 dark:bg-zinc-800" : "hover:bg-zinc-100 dark:hover:bg-zinc-900"
            }`}
          >
            <button type="button" onClick={() => onSelect(c.id)} className="min-w-0 flex-1 text-left">
              <div className="truncate text-sm">{c.title}</div>
              {c.tags.length > 0 && (
                <div className="mt-1 flex flex-wrap gap-1">
                  {c.tags.map((tag) => (
                    <span
                      key={tag}
                      className="rounded bg-indigo-50 px-1.5 py-px text-[10px] text-indigo-700 dark:bg-indigo-500/10 dark:text-indigo-300"
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              )}
            </button>
            <button
              type="button"
              onClick={() => onDelete(c.id)}
              className="invisible rounded p-1 text-zinc-400 hover:text-red-600 group-hover:visible"
              aria-label={`Delete ${c.title}`}
            >
              <TrashIcon />
            </button>
          </div>
        ))}
      </nav>
      <div className="border-t border-zinc-200 p-3 dark:border-zinc-800">
        <button
          type="button"
          onClick={onOpenDocuments}
          className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-zinc-700 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-900"
        >
          <FileIcon /> Documents & usage
        </button>
      </div>
    </aside>
  );
}
