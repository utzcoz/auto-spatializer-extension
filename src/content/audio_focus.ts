export interface MutableMediaLike {
  muted: boolean;
  isConnected?: boolean;
}

/**
 * Mutes every media element in `elements` except `activeElement`, recording each
 * modified element's original `muted` state in `savedStates` once so exit can
 * restore the host page cleanly without breaking streams or playback.
 */
export function applyExclusiveAudioFocus<T extends MutableMediaLike>(
  elements: Iterable<T>,
  activeElement: T | null,
  savedStates: Map<T, boolean>,
): void {
  for (const el of elements) {
    if (el === activeElement) {
      continue;
    }
    if (!savedStates.has(el)) {
      savedStates.set(el, el.muted);
    }
    if (!el.muted) {
      el.muted = true;
    }
  }
}

/**
 * Restores previously captured `muted` flags and clears `savedStates`.
 */
export function restoreAudioStates<T extends MutableMediaLike>(savedStates: Map<T, boolean>): void {
  for (const [el, wasMuted] of savedStates) {
    if (el.isConnected === false) {
      continue;
    }
    el.muted = wasMuted;
  }
  savedStates.clear();
}

function collectAllMediaElements(root: Document | ShadowRoot): HTMLMediaElement[] {
  const result: HTMLMediaElement[] = [];
  for (const el of root.querySelectorAll('video, audio')) {
    if (el instanceof HTMLMediaElement) {
      result.push(el);
    }
  }
  for (const el of root.querySelectorAll('*')) {
    if (el.shadowRoot) {
      result.push(...collectAllMediaElements(el.shadowRoot));
    }
  }
  return result;
}

/**
 * Coordinates single-source audio focus inside a frame/Shadow DOM tree while
 * spatialization is active, catching dynamically started background `<video>` /
 * `<audio>` playback and restoring original mute states on exit.
 */
export class AudioFocusManager {
  private readonly savedStates = new Map<HTMLMediaElement, boolean>();
  private activeElement: Element | null = null;
  private listening = false;

  public acquire(activeElement: Element | null): void {
    this.activeElement = activeElement;
    const mediaTarget = activeElement instanceof HTMLMediaElement ? activeElement : null;
    applyExclusiveAudioFocus(collectAllMediaElements(document), mediaTarget, this.savedStates);

    if (!this.listening) {
      document.addEventListener('play', this.onMediaPlay, { capture: true });
      this.listening = true;
    }
  }

  public release(): void {
    if (this.listening) {
      document.removeEventListener('play', this.onMediaPlay, true);
      this.listening = false;
    }
    this.activeElement = null;
    restoreAudioStates(this.savedStates);
  }

  private onMediaPlay = (e: Event): void => {
    const target = e.target;
    if (!(target instanceof HTMLMediaElement)) {
      return;
    }
    if (target === this.activeElement) {
      return;
    }
    if (!this.savedStates.has(target)) {
      this.savedStates.set(target, target.muted);
    }
    target.muted = true;
  };
}
