import React, { useEffect, useState } from "react";

interface AppShellProps {
  children: React.ReactNode;
}

export const AppShell: React.FC<AppShellProps> = ({ children }) => {
  const [engineOnline, setEngineOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let active = true;
    fetch("/internal/v1/health")
      .then((r) => r.json())
      .then((d) => {
        if (active) setEngineOnline(d?.status === "UP" && Boolean(d?.allModelsReady));
      })
      .catch(() => {
        if (active) setEngineOnline(false);
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-xs font-bold tracking-tight text-white shadow-sm">
              AG
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold tracking-tight text-slate-900">Ageify</span>
                <span className="hidden sm:inline-block rounded-full border border-slate-200 bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                  Age Verification                </span>
              </div>
            </div>
          </div>


        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6">{children}</main>

      <footer className="border-t border-slate-200 bg-white py-4">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-2 px-4 text-xs text-slate-500 sm:flex-row sm:px-6">
          <span>Ageify — Privacy-first age verification. No images are stored.</span>
          <div className="flex items-center gap-3">
            <span>
              Developed by <strong className="font-medium text-slate-700">Akshat Srivastava</strong>
            </span>
            <span className="text-slate-300">|</span>
            <a
              href="https://www.linkedin.com/in/sriakshat5/"
              target="_blank"
              rel="noopener noreferrer"
              className="font-medium text-slate-600 hover:text-slate-900 underline-offset-2 hover:underline"
            >
              LinkedIn
            </a>
            <a
              href="https://github.com/sri-akshat5"
              target="_blank"
              rel="noopener noreferrer"
              className="font-medium text-slate-600 hover:text-slate-900 underline-offset-2 hover:underline"
            >
              GitHub
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
};
