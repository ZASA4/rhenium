/**
 * Smart Dominant-Script BiDi detection & inline <bdi> segmentation.
 * Ensures mixed Arabic / English paragraphs render with natural punctuation.
 */

const RTL_CHAR_RE = /[\u0591-\u07FF\u200F\u202B\u202E\uFB1D-\uFDFD\uFE70-\uFEFC]/;
const ALPHA_CHAR_RE = /[\p{L}]/u;
const INLINE_LATIN_RUN_RE = /([A-Za-z][A-Za-z0-9_./:-]*(?:\s+[A-Za-z0-9_./:-]+)*)/g;
const INLINE_RTL_RUN_RE = /([\u0600-\u06FF][\u0600-\u06FF\s\u064B-\u065F]*)/g;

export type TextDir = "rtl" | "ltr";

/**
 * Returns "rtl" iff strong RTL characters are >= 40% of alphabetic characters, else "ltr".
 */
export function detectDominantDirection(text: string): TextDir {
  if (!text) return "ltr";
  let alphaCount = 0;
  let rtlCount = 0;
  for (const ch of text) {
    if (ALPHA_CHAR_RE.test(ch)) {
      alphaCount += 1;
      if (RTL_CHAR_RE.test(ch)) {
        rtlCount += 1;
      }
    }
  }
  if (alphaCount === 0) return "ltr";
  return rtlCount / alphaCount >= 0.4 ? "rtl" : "ltr";
}

export interface BidiSegment {
  text: string;
  isolate: boolean;
  dir: TextDir;
}

/**
 * Splits a plain-text paragraph into runs so opposite-script spans can be wrapped in <bdi>.
 */
export function segmentBidiRuns(text: string, paragraphDir?: TextDir): BidiSegment[] {
  const baseDir = paragraphDir ?? detectDominantDirection(text);
  const re = baseDir === "rtl" ? INLINE_LATIN_RUN_RE : INLINE_RTL_RUN_RE;
  const oppDir: TextDir = baseDir === "rtl" ? "ltr" : "rtl";

  const segments: BidiSegment[] = [];
  let lastIndex = 0;
  re.lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = re.exec(text)) !== null) {
    if (match.index > lastIndex) {
      segments.push({ text: text.slice(lastIndex, match.index), isolate: false, dir: baseDir });
    }
    segments.push({ text: match[0], isolate: true, dir: oppDir });
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < text.length) {
    segments.push({ text: text.slice(lastIndex), isolate: false, dir: baseDir });
  }

  return segments.length ? segments : [{ text, isolate: false, dir: baseDir }];
}
