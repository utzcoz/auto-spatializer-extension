import { describe, expect, it } from 'vitest';
import {
  applyExclusiveAudioFocus,
  type MutableMediaLike,
  restoreAudioStates,
} from '../src/content/audio_focus';

describe('applyExclusiveAudioFocus & restoreAudioStates', () => {
  it('mutes previous unmuted media while preserving the active video audio and already-muted elements', () => {
    const activeVideo: MutableMediaLike = { muted: false, isConnected: true };
    const previousVideo: MutableMediaLike = { muted: false, isConnected: true };
    const alreadyMutedAudio: MutableMediaLike = { muted: true, isConnected: true };
    const saved = new Map<MutableMediaLike, boolean>();

    applyExclusiveAudioFocus([activeVideo, previousVideo, alreadyMutedAudio], activeVideo, saved);

    expect(activeVideo.muted).toBe(false);
    expect(previousVideo.muted).toBe(true);
    expect(alreadyMutedAudio.muted).toBe(true);
    expect(saved.get(previousVideo)).toBe(false);
    expect(saved.get(alreadyMutedAudio)).toBe(true);

    restoreAudioStates(saved);
    expect(activeVideo.muted).toBe(false);
    expect(previousVideo.muted).toBe(false);
    expect(alreadyMutedAudio.muted).toBe(true);
    expect(saved.size).toBe(0);
  });

  it('mutes all media when spatializing a static image or page and restores connected elements on exit', () => {
    const playingVideo: MutableMediaLike = { muted: false, isConnected: true };
    const bgAudio: MutableMediaLike = { muted: false, isConnected: true };
    const removedVideo: MutableMediaLike = { muted: false, isConnected: false };
    const saved = new Map<MutableMediaLike, boolean>();

    applyExclusiveAudioFocus([playingVideo, bgAudio, removedVideo], null, saved);
    expect(playingVideo.muted).toBe(true);
    expect(bgAudio.muted).toBe(true);

    // Calling acquire a second time while already muted must not overwrite original unmuted state.
    applyExclusiveAudioFocus([playingVideo, bgAudio], null, saved);
    restoreAudioStates(saved);

    expect(playingVideo.muted).toBe(false);
    expect(bgAudio.muted).toBe(false);
    expect(removedVideo.muted).toBe(true);
  });
});
