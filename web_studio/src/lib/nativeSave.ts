import { authHeaders, mediaUrl } from "./api";
import type { MediaItem } from "../types";

type NativeBridge = {
  postMessage: (msg: Record<string, unknown>) => void;
};

function getNativeBridge(): NativeBridge | undefined {
  if (typeof window === "undefined") return undefined;
  return (window as unknown as {
    webkit?: { messageHandlers?: { rheniumNative?: NativeBridge } };
  }).webkit?.messageHandlers?.rheniumNative;
}

/**
 * Triggers native macOS NSSavePanel via WKScriptMessageHandler when inside Rhenium.app,
 * falling back cleanly to browser File System Access / authenticated download.
 */
export async function saveMediaToFolder(item: MediaItem, suggestedName?: string): Promise<boolean> {
  const filename = suggestedName || item.meta.display_filename || item.file_name || "rhenium_asset";
  const relPath =
    item.managed_rel_path ||
    (item.file_name.startsWith("files/") ? `media_library/${item.file_name}` : `media_library/${item.file_name}`);

  const bridge = getNativeBridge();
  if (bridge) {
    bridge.postMessage({
      action: "save_file",
      source_path: relPath,
      suggested_name: filename,
    });
    return true;
  }

  try {
    const resp = await fetch(mediaUrl(item.url), { headers: authHeaders() });
    if (!resp.ok) return false;
    const blob = await resp.blob();
    const picker = (window as unknown as {
      showSaveFilePicker?: (opts: { suggestedName: string }) => Promise<{
        createWritable: () => Promise<{ write: (b: Blob) => Promise<void>; close: () => Promise<void> }>;
      }>;
    }).showSaveFilePicker;
    if (picker) {
      const handle = await picker({ suggestedName: filename });
      const writable = await handle.createWritable();
      await writable.write(blob);
      await writable.close();
      return true;
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
    return true;
  } catch {
    return false;
  }
}
