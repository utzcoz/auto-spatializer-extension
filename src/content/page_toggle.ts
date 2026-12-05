import type { PageSpatializeStatus } from '../shared/types';

export class PageToggleButton {
  private readonly host: HTMLDivElement;
  private readonly shadow: ShadowRoot;
  private readonly button: HTMLButtonElement;
  private readonly dot: HTMLSpanElement;
  private readonly label: HTMLSpanElement;

  private enabled = true;
  private tempHidden = false;
  private status: PageSpatializeStatus = 'off';
  private readonly onToggle: () => void;

  constructor(onToggle: () => void) {
    this.onToggle = onToggle;

    this.host = document.createElement('div');
    this.host.setAttribute('data-auto-spatializer-toggle', '1');
    Object.assign(this.host.style, {
      position: 'fixed',
      right: '16px',
      bottom: '16px',
      zIndex: '2147483647',
      pointerEvents: 'none',
    });
    this.host.style.bottom = 'max(16px, env(safe-area-inset-bottom))';

    this.shadow = this.host.attachShadow({ mode: 'closed' });
    this.shadow.innerHTML = `
      <style>
        .as-toggle {
          pointer-events: auto;
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 9px 14px;
          border-radius: 999px;
          border: 1px solid rgba(148, 163, 184, 0.38);
          background: rgba(15, 23, 42, 0.88);
          backdrop-filter: blur(10px);
          color: #f8fafc;
          font: 600 12px/1 system-ui, -apple-system, sans-serif;
          letter-spacing: 0.01em;
          cursor: pointer;
          box-shadow: 0 8px 24px rgba(0, 0, 0, 0.42);
          transition: transform 120ms ease, background 140ms ease, border-color 140ms ease;
        }
        .as-toggle:hover {
          transform: translateY(-1px);
          border-color: rgba(191, 219, 254, 0.78);
        }
        .as-toggle[data-status="loading"] {
          background: rgba(30, 58, 138, 0.92);
          border-color: rgba(96, 165, 250, 0.75);
        }
        .as-toggle[data-status="active"] {
          background: rgba(185, 28, 28, 0.92);
          border-color: rgba(252, 165, 165, 0.82);
        }
        .as-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          background: linear-gradient(135deg, #22d3ee, #f472b6);
          flex-shrink: 0;
        }
        .as-toggle[data-status="loading"] .as-dot {
          background: #60a5fa;
          box-shadow: 0 0 8px #60a5fa;
        }
        .as-toggle[data-status="active"] .as-dot {
          background: #fecaca;
        }
        @media (pointer: coarse) {
          .as-toggle {
            min-height: 36px;
            padding: 10px 15px;
          }
        }
      </style>
      <button type="button" class="as-toggle" data-role="page-toggle" data-status="off">
        <span class="as-dot"></span>
        <span class="as-label">Spatialize Page (3D)</span>
      </button>
    `;

    this.button = this.shadow.querySelector('[data-role="page-toggle"]')!;
    this.dot = this.shadow.querySelector('.as-dot')!;
    this.label = this.shadow.querySelector('.as-label')!;

    this.button.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      this.onToggle();
    });
  }

  public mount(): void {
    const attach = () => {
      if (!this.host.isConnected && document.documentElement) {
        document.documentElement.appendChild(this.host);
      }
      this.syncVisibility();
    };
    if (document.documentElement) {
      attach();
    } else {
      window.addEventListener('DOMContentLoaded', attach, { once: true });
    }
  }

  public setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.syncVisibility();
  }

  public setTemporaryHidden(hidden: boolean): void {
    this.tempHidden = hidden;
    this.syncVisibility();
  }

  public setStatus(status: PageSpatializeStatus, detail?: string): void {
    this.status = status;
    this.button.setAttribute('data-status', status);
    if (status === 'active') {
      this.label.textContent = detail || 'Disable 3D';
      this.button.title = 'Exit page 3D spatialization';
    } else if (status === 'loading') {
      this.label.textContent = detail || 'Spatializing Page...';
      this.button.title = 'Click to cancel page spatialization';
    } else {
      this.label.textContent = detail || 'Spatialize Page (3D)';
      this.button.title = 'Spatialize entire page in 3D with local model';
    }
  }

  public dispose(): void {
    this.host.remove();
  }

  private syncVisibility(): void {
    const visible = this.enabled && !this.tempHidden;
    this.host.style.display = visible ? 'block' : 'none';
    this.dot.setAttribute('aria-hidden', 'true');
  }
}
