"use client";

import { useEffect, useRef, useState } from "react";

import { ImageIcon, SendIcon, StopIcon } from "./icons";

const IMAGE_TYPES = ["image/png", "image/jpeg", "image/gif", "image/webp"];

export interface PendingImage {
  file: File;
  url: string;
}

interface ComposerProps {
  streaming: boolean;
  supportsVision: boolean;
  maxChars: number;
  maxImages: number;
  maxImageMb: number;
  onSend: (text: string, images: PendingImage[]) => void;
  onStop: () => void;
}

export function Composer({ streaming, supportsVision, maxChars, maxImages, maxImageMb, onSend, onStop }: ComposerProps) {
  const [text, setText] = useState("");
  const [images, setImages] = useState<PendingImage[]>([]);
  const [warning, setWarning] = useState<string | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  // Auto-grow the textarea up to a max height.
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [text]);

  const addFiles = (files: Iterable<File>) => {
    const next = [...images];
    for (const file of files) {
      if (!IMAGE_TYPES.includes(file.type)) {
        setWarning(`${file.name}: only PNG, JPEG, GIF or WebP images are supported.`);
        continue;
      }
      if (file.size > maxImageMb * 1024 * 1024) {
        setWarning(`${file.name} is larger than ${maxImageMb} MB.`);
        continue;
      }
      if (next.length >= maxImages) {
        setWarning(`At most ${maxImages} images per message.`);
        break;
      }
      next.push({ file, url: URL.createObjectURL(file) });
    }
    setImages(next);
  };

  const tooLong = text.length > maxChars;
  const canSend = !streaming && !tooLong && (text.trim().length > 0 || images.length > 0);

  const submit = () => {
    if (!canSend) return;
    onSend(text.trim(), images);
    setText("");
    setImages([]);
    setWarning(null);
  };

  return (
    <div className="border-t border-zinc-200 bg-white/80 px-4 py-3 backdrop-blur dark:border-zinc-800 dark:bg-zinc-950/80">
      <div className="mx-auto max-w-3xl">
        {images.length > 0 && (
          <div className="mb-2 flex flex-wrap gap-2">
            {images.map((img) => (
              <div key={img.url} className="group relative">
                {/* eslint-disable-next-line @next/next/no-img-element -- local blob preview */}
                <img src={img.url} alt={img.file.name} className="h-16 w-16 rounded-lg object-cover" />
                <button
                  type="button"
                  onClick={() => setImages(images.filter((i) => i !== img))}
                  className="absolute -right-1.5 -top-1.5 hidden h-5 w-5 items-center justify-center rounded-full bg-zinc-900 text-xs text-white group-hover:flex"
                  aria-label={`Remove ${img.file.name}`}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        )}
        <div className="flex items-end gap-2 rounded-2xl border border-zinc-300 bg-white p-2 shadow-sm focus-within:border-indigo-400 dark:border-zinc-700 dark:bg-zinc-900">
          {supportsVision && (
            <>
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                className="rounded-lg p-2 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-800 dark:hover:bg-zinc-800 dark:hover:text-zinc-200"
                title="Attach images"
                aria-label="Attach images"
              >
                <ImageIcon />
              </button>
              <input
                ref={fileRef}
                type="file"
                accept={IMAGE_TYPES.join(",")}
                multiple
                hidden
                onChange={(e) => {
                  addFiles(e.target.files ?? []);
                  e.target.value = "";
                }}
              />
            </>
          )}
          <textarea
            ref={textareaRef}
            value={text}
            rows={1}
            placeholder="Message Nexus…  (Shift+Enter for a new line)"
            onChange={(e) => setText(e.target.value)}
            onPaste={(e) => {
              const pasted = Array.from(e.clipboardData.files).filter((f) => f.type.startsWith("image/"));
              if (pasted.length && supportsVision) {
                e.preventDefault();
                addFiles(pasted);
              }
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                submit();
              }
            }}
            className="max-h-56 flex-1 resize-none bg-transparent px-1 py-2 text-sm outline-none placeholder:text-zinc-400"
          />
          {streaming ? (
            <button
              type="button"
              onClick={onStop}
              className="flex items-center gap-1.5 rounded-xl bg-zinc-900 px-3 py-2 text-sm font-medium text-white hover:bg-zinc-700 dark:bg-zinc-100 dark:text-zinc-900"
            >
              <StopIcon /> Stop
            </button>
          ) : (
            <button
              type="button"
              onClick={submit}
              disabled={!canSend}
              className="flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Send <SendIcon />
            </button>
          )}
        </div>
        <div className="mt-1.5 flex justify-between px-1 text-[11px] text-zinc-500">
          <span className={warning ? "text-amber-600" : ""}>{warning ?? "Responses can be wrong. Check important facts."}</span>
          <span className={tooLong ? "font-semibold text-red-600" : ""}>
            {text.length.toLocaleString()} / {maxChars.toLocaleString()}
          </span>
        </div>
      </div>
    </div>
  );
}
