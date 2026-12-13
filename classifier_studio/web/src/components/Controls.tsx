import { AlertCircle, Check, Copy, LoaderCircle, SlidersHorizontal, X } from "lucide-react";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";

export function Heading({ title, children, onSettings, settings = "Settings" }: {
  title: string;
  children: ReactNode;
  onSettings?: () => void;
  settings?: string;
}) {
  return (
    <div className="heading">
      <div>
        <h1>{title}</h1>
        <p>{children}</p>
      </div>
      {onSettings && (
        <button type="button" className="quiet settings" onClick={onSettings} aria-haspopup="dialog">
          <SlidersHorizontal /> {settings}
        </button>
      )}
    </div>
  );
}

export function StepSection({ title, action, children, className = "" }: {
  title: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  const id = useId();
  return (
    <section className={"step-section " + className} aria-labelledby={id}>
      <div className="section-title">
        <h2 id={id}>{title}</h2>
        {action}
      </div>
      <div className="step-panel">{children}</div>
    </section>
  );
}

// Native modal focus containment also keeps the review keys out of settings.
export function Drawer({ title, open, onClose, children, footer, busy = false }: {
  title: string;
  open: boolean;
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
  busy?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const id = useId();
  useEffect(() => {
    const dialog = ref.current!;
    if (open) {
      dialog.showModal();
      dialog.querySelector(".drawer-body")?.scrollTo(0, 0);
    } else dialog.close();
    return () => dialog.close();
  }, [open]);

  return (
    <dialog className="drawer" ref={ref} aria-labelledby={id}
      onCancel={e => { e.preventDefault(); if (!busy) onClose(); }}
      onClick={e => { if (!busy && e.target === e.currentTarget) onClose(); }}>
      <div className="drawer-inner">
        <header className="between">
          <h2 id={id}>{title}</h2>
          <button type="button" className="quiet icon-key" aria-label="Close" disabled={busy} onClick={onClose}><X/></button>
        </header>
        <div className="drawer-body stack">{children}</div>
        {footer && <footer>{footer}</footer>}
      </div>
    </dialog>
  );
}

export function Notice({ children }: { children: ReactNode }) {
  return <div className="notice" role="alert"><AlertCircle/>{children}</div>;
}

export const message = (error: unknown) => error instanceof Error ? error.message : String(error);
export const format = (value?: number | null) =>
  typeof value === "number" && Number.isFinite(value) ? value.toLocaleString("en-US") : "-";
export const shortName = (name: string) => name.replace(/ \((?:HALO-136 Showcase|Fallback · CC0-1.0|3-Way \+ Abstain)\)$/, "");

export function Working({ children }: { children: ReactNode }) {
  return <span className="inline" role="status"><LoaderCircle className="spin"/>{children}</span>;
}

export function CopyButton({ text, children }: { text: string; children: ReactNode }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  useEffect(() => {
    if (state === "idle") return;
    const timeout = setTimeout(() => setState("idle"), 3000);
    return () => clearTimeout(timeout);
  }, [state]);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setState("copied");
    } catch {
      setState("failed");
    }
  };

  return (
    <button type="button" className="quiet" aria-live="polite" onClick={() => void copy()}>
      {state === "copied" ? <><Check/>Copied</> : state === "failed" ? <><AlertCircle/>Copy blocked</> : <><Copy/>{children}</>}
    </button>
  );
}
