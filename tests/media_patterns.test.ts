import { describe, expect, it } from 'vitest';
import {
  computeQuickFrameSignature,
  deduplicateOverlappingTargets,
  extractCssBackgroundImageUrl,
  isDecorativeStripBanner,
  isFrameVisuallyBlank,
  isPlaceholderImageUrl,
  parseSrcsetHighestUrl,
  resolveBestImageUrl,
} from '../src/shared/media_patterns';

describe('isPlaceholderImageUrl', () => {
  it('flags empty, blank, script, and 1px spacer URLs', () => {
    expect(isPlaceholderImageUrl('')).toBe(true);
    expect(isPlaceholderImageUrl('about:blank')).toBe(true);
    expect(isPlaceholderImageUrl('javascript:void(0)')).toBe(true);
    expect(
      isPlaceholderImageUrl(
        'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7',
      ),
    ).toBe(true);
    expect(
      isPlaceholderImageUrl(
        'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"></svg>',
      ),
    ).toBe(true);
    expect(isPlaceholderImageUrl('https://cdn.example.com/photo.jpg')).toBe(false);
  });
});

describe('extractCssBackgroundImageUrl', () => {
  it('extracts quoted, unquoted, multi-layer gradient, and image-set URLs', () => {
    expect(extractCssBackgroundImageUrl('none')).toBeNull();
    expect(extractCssBackgroundImageUrl('linear-gradient(180deg, #000, #fff)')).toBeNull();
    expect(extractCssBackgroundImageUrl('url("https://example.com/hero.webp")')).toBe(
      'https://example.com/hero.webp',
    );
    expect(
      extractCssBackgroundImageUrl(
        "linear-gradient(to bottom, rgba(0,0,0,0.4), transparent), url('https://example.com/card.jpg')",
      ),
    ).toBe('https://example.com/card.jpg');
    expect(
      extractCssBackgroundImageUrl(
        'image-set(url(https://example.com/1x.jpg) 1x, url(https://example.com/2x.jpg) 2x)',
      ),
    ).toBe('https://example.com/2x.jpg');
    expect(
      extractCssBackgroundImageUrl(
        'url("data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")',
      ),
    ).toBeNull();
  });
});

describe('parseSrcsetHighestUrl & resolveBestImageUrl', () => {
  it('picks the highest-resolution candidate even when CDN URLs contain commas', () => {
    const srcset =
      'https://cdn.example.com/img/w_400,f_auto/pic.jpg 400w, https://cdn.example.com/img/w_1600,f_auto/pic.jpg 1600w';
    expect(parseSrcsetHighestUrl(srcset)).toBe('https://cdn.example.com/img/w_1600,f_auto/pic.jpg');
  });

  it('prefers lazy-loaded data attributes when src is a placeholder and resolves relative URLs', () => {
    const url = resolveBestImageUrl({
      src: 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7',
      dataSrc: '/assets/gallery/shot-hd.jpg',
      baseUrl: 'https://photos.example.com/album/1',
    });
    expect(url).toBe('https://photos.example.com/assets/gallery/shot-hd.jpg');

    expect(
      resolveBestImageUrl({
        currentSrc: 'https://example.com/small.jpg',
        dataHiResSrc: 'https://example.com/ultra.jpg',
      }),
    ).toBe('https://example.com/ultra.jpg');
  });
});

describe('deduplicateOverlappingTargets', () => {
  it('keeps video over overlapping poster image or css background while preserving separate items', () => {
    const kept = deduplicateOverlappingTargets([
      {
        id: 'poster-bg',
        kind: 'css-bg',
        rect: { left: 20, top: 40, width: 480, height: 270 },
      },
      {
        id: 'poster-img',
        kind: 'img',
        rect: { left: 20, top: 40, width: 480, height: 270 },
      },
      {
        id: 'main-video',
        kind: 'video',
        rect: { left: 20, top: 40, width: 480, height: 270 },
      },
      {
        id: 'side-photo',
        kind: 'img',
        rect: { left: 540, top: 40, width: 480, height: 270 },
      },
    ]);
    expect(kept.map((item) => item.id)).toEqual(['main-video', 'side-photo']);
  });
});

describe('isFrameVisuallyBlank & computeQuickFrameSignature', () => {
  it('detects all-black/transparent buffers and differentiates painted frames', () => {
    const blank = new Uint8ClampedArray(64 * 4);
    expect(isFrameVisuallyBlank(blank)).toBe(true);

    const blackOpaque = new Uint8ClampedArray(64 * 4);
    for (let i = 3; i < blackOpaque.length; i += 4) {
      blackOpaque[i] = 255;
    }
    expect(isFrameVisuallyBlank(blackOpaque)).toBe(true);

    const lit = new Uint8ClampedArray(64 * 4);
    for (let i = 0; i < lit.length; i += 4) {
      lit[i] = 120;
      lit[i + 1] = 200;
      lit[i + 2] = 60;
      lit[i + 3] = 255;
    }
    expect(isFrameVisuallyBlank(lit)).toBe(false);

    const lit2 = new Uint8ClampedArray(lit);
    lit2[0] = 240;
    expect(computeQuickFrameSignature(lit)).not.toBe(computeQuickFrameSignature(lit2));
  });
});

describe('isDecorativeStripBanner', () => {
  it('flags wide low-height header strips while keeping carousels, cards, and hero media', () => {
    expect(isDecorativeStripBanner({ left: 0, top: 0, width: 1425, height: 155 }, 1440)).toBe(true);
    expect(isDecorativeStripBanner({ left: 60, top: 265, width: 510, height: 287 }, 1440)).toBe(
      false,
    );
    expect(isDecorativeStripBanner({ left: 590, top: 265, width: 245, height: 138 }, 1440)).toBe(
      false,
    );
    expect(isDecorativeStripBanner({ left: 0, top: 0, width: 1440, height: 600 }, 1440)).toBe(
      false,
    );
  });
});
