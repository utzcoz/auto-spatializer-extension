const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '::1', '[::1]']);

const BLOCKED_METADATA_HOSTS = new Set([
  '169.254.169.254',
  '[::ffff:169.254.169.254]',
  'metadata.google.internal',
  'metadata.goog',
  '100.100.100.200',
]);

/** Returns true if a hostname refers to the local loopback interface. */
export function isLoopbackHost(hostname: string): boolean {
  const lower = hostname.trim().toLowerCase();
  return LOOPBACK_HOSTS.has(lower);
}

/** Returns true if a hostname matches a known cloud instance metadata endpoint. */
export function isBlockedMetadataHost(hostname: string): boolean {
  const lower = hostname.trim().toLowerCase().replace(/\.$/, '');
  return BLOCKED_METADATA_HOSTS.has(lower);
}

/**
 * Validates model and local LLM endpoint URLs: requires HTTPS for remote servers,
 * allowing HTTP strictly on loopback addresses for local development/Ollama.
 */
export function isSafeEndpointUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl.trim());
    if (isBlockedMetadataHost(parsed.hostname)) {
      return false;
    }
    if (parsed.protocol === 'https:') {
      return true;
    }
    if (parsed.protocol === 'http:') {
      return isLoopbackHost(parsed.hostname);
    }
    return false;
  } catch {
    return false;
  }
}

/**
 * Validates background image proxy URLs: allows HTTP(S) only and blocks
 * well-known cloud instance metadata endpoints.
 */
export function isSafeImageFetchUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl.trim());
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
      return false;
    }
    return !isBlockedMetadataHost(parsed.hostname);
  } catch {
    return false;
  }
}

/**
 * Extracts and verifies a strict `image/*` MIME type from a Content-Type header.
 * Returns the lowercased MIME string, or `null` if non-image or malformed.
 */
export function isAllowedImageMime(contentType: string | null | undefined): string | null {
  if (!contentType) {
    return null;
  }
  const bare = contentType.split(';')[0]?.trim().toLowerCase();
  if (!bare || !/^image\/[a-z0-9.+-]+$/i.test(bare)) {
    return null;
  }
  return bare;
}

/**
 * Allows ambient cookies on background image fetches only when the target image
 * shares the exact same origin as the requesting tab/frame.
 */
export function shouldIncludeCredentials(imageUrl: string, senderUrl?: string): boolean {
  if (!senderUrl) {
    return false;
  }
  try {
    const imgOrigin = new URL(imageUrl).origin;
    const senderOrigin = new URL(senderUrl).origin;
    return imgOrigin !== 'null' && imgOrigin === senderOrigin;
  } catch {
    return false;
  }
}

/**
 * Strips newlines/control characters and truncates untrusted page metadata
 * before interpolation into LLM prompts.
 */
export function sanitizePromptTitle(rawTitle: string): string {
  const cleaned = (rawTitle || '')
    .replace(/\p{Cc}+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return cleaned.slice(0, 120);
}
