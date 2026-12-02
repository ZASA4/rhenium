/**
 * Authenticated local transport for RHENIUM v1.0.
 * Attaches the per-launch 256-bit X-Rhenium-Token injected by native_shell/.
 */

declare global {
  interface Window {
    __RHENIUM_TOKEN__?: string;
    __RHENIUM_NATIVE_SHELL__?: boolean;
    __rheniumQuickAsk?: (prompt: string) => void;
  }
}

const SESSION_KEY = "rhenium_session_token";

export function getAuthToken(): string {
  if (typeof window === "undefined") return "";
  if (window.__RHENIUM_TOKEN__) {
    return window.__RHENIUM_TOKEN__;
  }
  const params = new URLSearchParams(window.location.search);
  const fromUrl = params.get("rt");
  if (fromUrl) {
    try {
      sessionStorage.setItem(SESSION_KEY, fromUrl);
      params.delete("rt");
      const clean = `${window.location.pathname}${params.toString() ? `?${params.toString()}` : ""}${window.location.hash}`;
      window.history.replaceState({}, "", clean);
    } catch {
      // ignore storage restrictions
    }
    window.__RHENIUM_TOKEN__ = fromUrl;
    return fromUrl;
  }
  try {
    const stored = sessionStorage.getItem(SESSION_KEY);
    if (stored) {
      window.__RHENIUM_TOKEN__ = stored;
      return stored;
    }
  } catch {
    // ignore
  }
  return "";
}

export function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const token = getAuthToken();
  const base: Record<string, string> = {};
  if (token) {
    base["X-Rhenium-Token"] = token;
  }
  return { ...base, ...(extra ?? {}) };
}

export function mediaUrl(url: string): string {
  const token = getAuthToken();
  if (!token || !url) return url;
  if (url.includes("rt=")) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}rt=${encodeURIComponent(token)}`;
}

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

export async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    ...authHeaders(),
    ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
    ...((init?.headers as Record<string, string> | undefined) ?? {}),
  };

  const resp = await fetch(path, { ...init, headers });
  if (!resp.ok) {
    let detail: unknown = null;
    let message = `Request failed (${resp.status})`;
    try {
      const data = await resp.json();
      detail = data?.detail ?? data;
      if (typeof detail === "string") {
        message = detail;
      } else if (detail && typeof detail === "object" && "message" in detail) {
        message = String((detail as { message: unknown }).message);
      }
    } catch {
      // keep default message
    }
    throw new ApiError(resp.status, message, detail);
  }
  return (await resp.json()) as T;
}

export interface SSEHandlers {
  onEvent: (event: string, data: Record<string, unknown>) => void;
  onError?: (err: Error) => void;
  onDone?: () => void;
}

async function consumeSSEStream(resp: Response, handlers: SSEHandlers): Promise<void> {
  if (!resp.ok) {
    let detail: unknown = null;
    let message = `Stream failed (${resp.status})`;
    try {
      const data = await resp.json();
      detail = data?.detail ?? data;
      if (typeof detail === "string") message = detail;
      else if (detail && typeof detail === "object" && "message" in detail) {
        message = String((detail as { message: unknown }).message);
      }
    } catch {
      // ignore
    }
    throw new ApiError(resp.status, message, detail);
  }
  if (!resp.body) {
    handlers.onDone?.();
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIndex = buffer.indexOf("\n\n");
    while (sepIndex !== -1) {
      const rawBlock = buffer.slice(0, sepIndex).trim();
      buffer = buffer.slice(sepIndex + 2);
      if (rawBlock) {
        let eventName = "message";
        const dataLines: string[] = [];
        for (const line of rawBlock.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        const payloadText = dataLines.join("\n");
        if (payloadText) {
          try {
            const parsed = JSON.parse(payloadText) as Record<string, unknown>;
            handlers.onEvent(eventName, parsed);
          } catch {
            handlers.onEvent(eventName, { raw: payloadText });
          }
        }
      }
      sepIndex = buffer.indexOf("\n\n");
    }
  }
  handlers.onDone?.();
}

export async function streamPostSSE(
  path: string,
  body: Record<string, unknown>,
  handlers: SSEHandlers,
  signal?: AbortSignal
): Promise<void> {
  const resp = await fetch(path, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(body),
    signal,
  });
  await consumeSSEStream(resp, handlers);
}

export async function streamGetSSE(
  path: string,
  handlers: SSEHandlers,
  signal?: AbortSignal
): Promise<void> {
  const resp = await fetch(path, {
    method: "GET",
    headers: authHeaders(),
    signal,
  });
  await consumeSSEStream(resp, handlers);
}
