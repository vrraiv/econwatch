import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { X } from "lucide-react";

/**
 * Smooth-scrolls a persistent detail card into view below the sticky header when it is off-screen.
 * Pair with `scroll-mt-[calc(var(--header-h)+12px)]` on the referenced element.
 */
export function useRevealDetail<T extends HTMLElement = HTMLDivElement>() {
  const detailRef = useRef<T | null>(null);

  const revealDetail = useCallback(() => {
    const el = detailRef.current;
    if (!el || typeof window === "undefined") return;
    const rawVar = getComputedStyle(document.documentElement)
      .getPropertyValue("--header-h")
      .trim();
    const headerH = Number.parseFloat(rawVar) || 88;
    const rect = el.getBoundingClientRect();
    const outOfView = rect.top < headerH - 4 || rect.top > window.innerHeight * 0.55;
    if (outOfView) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, []);

  return { detailRef, revealDetail };
}

function useDialogFocusAndEscape(
  active: boolean,
  onClose: () => void,
  dialogRef: React.RefObject<HTMLDivElement | null>,
) {
  useEffect(() => {
    if (!active || typeof window === "undefined") return;
    const prevFocused = document.activeElement as HTMLElement | null;
    dialogRef.current?.focus({ preventScroll: true });

    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
        return;
      }
      if (e.key === "Tab" && dialogRef.current) {
        const focusables = dialogRef.current.querySelectorAll<HTMLElement>(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
        );
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      prevFocused?.focus?.({ preventScroll: true });
    };
  }, [active, onClose, dialogRef]);
}

interface ModalSheetProps {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  children: ReactNode;
}

/**
 * Accessible bottom-sheet on mobile (`<md`) and centered modal dialog on `>=md` (`EconomyPicker`, `IndicatorPicker`).
 */
export function ModalSheet({ open, onClose, title, subtitle, children }: ModalSheetProps) {
  const dialogRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open || typeof window === "undefined") return;
    const scrollbarW = window.innerWidth - document.documentElement.clientWidth;
    const prevOverflow = document.body.style.overflow;
    const prevPadRight = document.body.style.paddingRight;
    document.body.style.overflow = "hidden";
    if (scrollbarW > 0) {
      document.body.style.paddingRight = `${scrollbarW}px`;
    }
    return () => {
      document.body.style.overflow = prevOverflow;
      document.body.style.paddingRight = prevPadRight;
    };
  }, [open]);

  useDialogFocusAndEscape(open, onClose, dialogRef);

  if (!open) return null;

  return (
    <>
      <div
        className="fixed inset-0 z-40 bg-slate-950/75 backdrop-blur-xs"
        onClick={onClose}
        aria-hidden="true"
      />
      <div
        ref={dialogRef}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className="fixed inset-x-0 bottom-0 z-50 max-h-[85dvh] min-w-0 overflow-x-hidden overflow-y-auto overscroll-contain rounded-t-2xl border-t border-slate-700 bg-slate-900 p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] shadow-2xl focus:outline-none md:inset-x-auto md:top-16 md:bottom-auto md:left-1/2 md:max-h-[80dvh] md:w-[calc(100vw-2rem)] md:max-w-2xl md:-translate-x-1/2 md:rounded-2xl md:border md:p-4"
      >
        <div className="mx-auto mb-2 h-1 w-10 rounded-full bg-slate-700 md:hidden" />
        <div className="mb-3 flex items-start justify-between gap-2 border-b border-slate-800 pb-2.5">
          <div className="min-w-0">
            <h3 className="truncate text-sm font-semibold text-white">{title}</h3>
            {subtitle && <p className="mt-0.5 text-[11px] text-slate-300">{subtitle}</p>}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close panel"
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700 hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        {children}
      </div>
    </>
  );
}

interface ResponsiveInspectorProps {
  open: boolean;
  onClose: () => void;
  title: string;
  children: ReactNode;
  emptyState: ReactNode;
  className?: string;
  scrollRestoreKey?: string;
}

/**
 * Transient inspector (`ChangeHeatmap`): fixed accessible bottom-sheet below `xl` (`<1280px`)
 * and direct `xl:sticky` grid-item side panel on `xl:+` (`>=1280px`) so it sticks down the full 49-row matrix.
 */
export function ResponsiveInspector({
  open,
  onClose,
  title,
  children,
  emptyState,
  className = "",
  scrollRestoreKey,
}: ResponsiveInspectorProps) {
  const sheetRef = useRef<HTMLDivElement | null>(null);
  const [isBelowXl, setIsBelowXl] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth < 1280 : false,
  );

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onResize = () => setIsBelowXl(window.innerWidth < 1280);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const modalOpen = open && isBelowXl;

  useEffect(() => {
    if (!modalOpen || typeof window === "undefined") return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = prevOverflow;
    };
  }, [modalOpen]);

  useDialogFocusAndEscape(modalOpen, onClose, sheetRef);

  if (isBelowXl) {
    if (!open) return null;
    return (
      <>
        <div
          className="fixed inset-0 z-40 bg-slate-950/75 backdrop-blur-xs"
          onClick={onClose}
          aria-hidden="true"
        />
        <div
          ref={sheetRef}
          tabIndex={-1}
          role="dialog"
          aria-modal="true"
          aria-label={title}
          className="fixed inset-x-0 bottom-0 z-50 max-h-[82dvh] min-w-0 overflow-x-hidden overflow-y-auto overscroll-contain rounded-t-2xl border-t border-slate-700 bg-slate-900 p-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] shadow-2xl focus:outline-none"
        >
          <div className="mx-auto mb-2 h-1 w-10 rounded-full bg-slate-700" />
          {children}
        </div>
      </>
    );
  }

  // Wide Desktop (`>=1280px`): direct grid item with `self-start sticky` so it sticks across the full grid row height
  return (
    <div
      data-scroll-restore={scrollRestoreKey}
      className={`sticky top-[calc(var(--header-h)+12px)] max-h-[calc(100dvh-var(--header-h)-24px)] min-w-0 self-start overflow-x-hidden overflow-y-auto rounded-xl border border-slate-700/80 bg-slate-900 p-4 ${className}`}
    >
      {open ? children : emptyState}
    </div>
  );
}
