"""Imaging utilities: normalization, palettes, contact sheets, and packers."""

from __future__ import annotations

from .animator import (
    animate_attack,
    animate_death,
    animate_hurt,
    animate_idle,
    animate_walk,
    generate_action_suite,
)
from .contactsheet import make_contact_sheet, make_preview_gif, save_asset_previews, save_gif
from .normalize import k_centroid_downscale, normalize_sprite
from .packer import FrameInput, extrude_image, pack_atlas
from .palette import make_ramp, parse_palette, snap_to_palette

__all__ = [
    "FrameInput",
    "animate_attack",
    "animate_death",
    "animate_hurt",
    "animate_idle",
    "animate_walk",
    "extrude_image",
    "generate_action_suite",
    "k_centroid_downscale",
    "make_contact_sheet",
    "make_preview_gif",
    "make_ramp",
    "normalize_sprite",
    "pack_atlas",
    "parse_palette",
    "save_asset_previews",
    "save_gif",
    "snap_to_palette",
]
