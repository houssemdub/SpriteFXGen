"""THINK.md Phase 5 tests: pure video-to-sprite post-processing."""

from __future__ import annotations

import numpy as np
from PIL import Image

from spritefxgen.imaging.video import (
    find_loop_segment,
    key_out_background,
    palette_is_locked,
    process_video,
    register_frames,
    remove_flicker,
    select_key_poses,
)

PALETTE = ["#172038", "#a53030", "#4f8fba", "#e7d5b3"]
KEY = (255, 0, 255)


def make_clip(frames: int = 12, size: int = 128) -> list[Image.Image]:
    out = []
    for i in range(frames):
        arr = np.zeros((size, size, 4), dtype=np.uint8)
        arr[:, :, :3] = KEY
        arr[:, :, 3] = 255
        x = 20 + i * 4
        arr[80:110, x : x + 16] = [165, 48, 48, 255]  # body
        arr[70:80, x + 4 : x + 12] = [231, 213, 179, 255]  # head
        out.append(Image.fromarray(arr, mode="RGBA"))
    return out


def test_key_out_and_pixelize_are_palette_locked_and_transparent():
    clip = make_clip()
    result = process_video(
        clip,
        "walk",
        target_size=32,
        palette_colors=PALETTE,
        key_color=KEY,
        loop=False,
    )
    assert len(result.frames) == len(clip)
    for frame in result.frames:
        assert frame.size == (32, 32)
        arr = np.array(frame)
        assert not np.any(np.all(arr[:, :, :3] == KEY, axis=2) & (arr[:, :, 3] > 0))
    assert palette_is_locked(result.frames, PALETTE)
    assert result.action == "walk"
    assert result.target_size == 32
    assert result.source_frames == len(clip)


def test_registration_keeps_relative_motion_and_lands_on_the_pivot():
    clip = make_clip()
    # Simulate a jump: the body rises in the middle of the clip.
    shifted = []
    for i, frame in enumerate(clip):
        offset = -10 if 3 <= i <= 6 else 0
        canvas = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        canvas.paste(frame, (0, offset), frame)
        shifted.append(canvas)
    registered, _offset = register_frames(shifted, pivot=(0.5, 0.88))
    grounds = []
    for frame in registered:
        ys, _xs = np.nonzero(np.array(frame)[:, :, 3] > 0)
        grounds.append(int(ys.max()))
    assert min(grounds) < max(grounds), "registration erased the jump"
    assert abs(float(np.median(grounds)) - 0.88 * registered[0].height) <= 2


def test_flicker_removal_drops_single_frame_speckles():
    clean = key_out_background(make_clip(frames=5, size=128), key_color=KEY)
    flickered = []
    for index, frame in enumerate(clean):
        if index == 2:
            arr = np.array(frame)
            arr[10, 10] = [231, 213, 179, 255]
            frame = Image.fromarray(arr, mode="RGBA")
        flickered.append(frame)
    cleaned = remove_flicker(flickered)
    assert cleaned is not None
    arr = np.array(cleaned[2])
    assert arr[10, 10, 3] == 0, "isolated speckle survived flicker removal"
    # The body is large and must survive.
    assert np.count_nonzero(arr[:, :, 3]) > 0


def test_loop_segment_picks_the_smallest_seam():
    frames = []
    for i in range(12):
        arr = np.zeros((32, 32, 4), dtype=np.uint8)
        x = 2 + (i % 8) * 3
        arr[10:24, x : x + 8] = [165, 48, 48, 255]
        frames.append(Image.fromarray(arr, mode="RGBA"))
    start, end, seam = find_loop_segment(frames)
    assert 0 <= start < end < len(frames)
    assert seam >= 0
    assert start == 0 and end == 8, (start, end, seam)


def test_key_pose_selection():
    frames = make_clip(frames=16, size=128)
    walk = select_key_poses(frames, "walk")
    assert 4 <= len(walk) <= 8
    assert list(walk) == sorted(set(walk))
    attack = select_key_poses(frames, "attack")
    assert attack == (0, 5, 10, 15)


def test_process_video_is_deterministic():
    clip = make_clip()
    first = process_video(clip, "walk", target_size=32, palette_colors=PALETTE, key_color=KEY, loop=False)
    second = process_video(clip, "walk", target_size=32, palette_colors=PALETTE, key_color=KEY, loop=False)
    assert [f.tobytes() for f in first.frames] == [f.tobytes() for f in second.frames]
    assert first.key_poses == second.key_poses
    assert first.seam_difference == second.seam_difference
