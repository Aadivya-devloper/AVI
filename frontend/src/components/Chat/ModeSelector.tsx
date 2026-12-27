
import { useEffect, useState } from 'react';
import { ASSISTANT_MODES, DEFAULT_MODE, type AssistantMode } from '../../lib/assistantModes';

const STORAGE_KEY = 'avi.assistant-mode';

export function ModeSelector() {
  const [mode, setMode] = useState<AssistantMode>(() => {
    const saved = localStorage.getItem(STORAGE_KEY) as AssistantMode | null;
    return saved && saved in ASSISTANT_MODES ? saved : DEFAULT_MODE;
  });

 useEffect(() => {
  localStorage.setItem(STORAGE_KEY, mode);
  document.documentElement.dataset.assistantMode = mode;
  window.dispatchEvent(new Event('avi-mode-change'));
}, [mode]);
  return (
    <div className="mode-environment mode-transition flex flex-col gap-2 px-4 py-3" data-assistant-mode={mode}>
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="text-[10px] uppercase tracking-[.22em]" style={{ color: 'var(--mode-accent)' }}>
            Active intelligence mode
          </div>
          <div className="text-sm font-semibold" style={{ color: 'var(--color-text)' }}>
            {ASSISTANT_MODES[mode].name}
            <span className="ml-2 text-xs font-normal" style={{ color: 'var(--color-text-secondary)' }}>
              {ASSISTANT_MODES[mode].subtitle}
            </span>
          </div>
        </div>
        <span className="mode-indicator shrink-0" aria-label="Mode active" />
      </div>
      <div className="flex gap-2 overflow-x-auto pb-1" role="group" aria-label="Choose assistant mode">
        {Object.values(ASSISTANT_MODES).map((item) => (
          <button
            key={item.id}
            type="button"
            className="mode-button shrink-0 rounded-full px-3 py-1.5 text-xs"
            aria-pressed={mode === item.id}
            onClick={() => setMode(item.id)}
            style={{
              color: mode === item.id ? 'var(--mode-accent)' : 'var(--color-text-secondary)',
              background: mode === item.id ? 'var(--mode-glow)' : 'transparent',
            }}
          >
            {item.name}
          </button>
        ))}
      </div>
    </div>
  );
}
