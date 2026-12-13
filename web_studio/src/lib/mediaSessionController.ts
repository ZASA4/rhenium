/**
 * Single-Owner Media Session Controller (Zero DOM scraping, Zero ghost audio).
 * Every `<video>` and `<audio>` element registers deterministically via React ref + useEffect.
 */

const mediaRegistry = new Map<string, HTMLMediaElement>();
let activeOwnerId: string | null = null;

function detachMediaElement(el: HTMLMediaElement, hardDetach: boolean): void {
  try {
    el.pause();
  } catch {
    // ignore
  }
  try {
    el.currentTime = 0;
  } catch {
    // ignore
  }
  if (hardDetach) {
    try {
      el.removeAttribute("src");
      el.src = "";
      el.load();
    } catch {
      // ignore
    }
  }
}

export function registerMedia(id: string, el: HTMLMediaElement | null): () => void {
  if (!el) {
    return () => {};
  }
  mediaRegistry.set(id, el);
  return () => {
    unregisterMedia(id, true);
  };
}

export function unregisterMedia(id: string, hardDetach = true): void {
  const existing = mediaRegistry.get(id);
  if (existing) {
    detachMediaElement(existing, hardDetach);
    mediaRegistry.delete(id);
  }
  if (activeOwnerId === id) {
    activeOwnerId = null;
  }
}

export function claimPlayback(
  ownerId: string | null,
  opts: { hardDetachOthers?: boolean } = {}
): void {
  const hardDetach = opts.hardDetachOthers ?? ownerId === null;
  activeOwnerId = ownerId;
  for (const [id, el] of mediaRegistry.entries()) {
    if (id !== ownerId) {
      detachMediaElement(el, hardDetach);
    }
  }
}

export function stopAllRegisteredMedia(): void {
  claimPlayback(null, { hardDetachOthers: true });
}

export function getActiveMediaOwner(): string | null {
  return activeOwnerId;
}

export function getRegisteredMediaCount(): number {
  return mediaRegistry.size;
}
