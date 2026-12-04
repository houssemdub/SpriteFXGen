"""Base provider protocol and types for sprite generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from PIL import Image


@dataclass
class AssetSpec:
    id: str
    prompt: str
    caption: str = ""
    kind: str = "still"
    size: int = 32
    w: int = 32
    h: int = 32
    anchor: str = "feet"
    seed: int = 0
    n: int = 4
    palette_id: str = "master"
    palette: list[str] = field(default_factory=list)
    outline: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneratedImage:
    image: Image.Image
    seed: int
    index: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    def generate(self, spec: AssetSpec, seed: int, n: int) -> list[GeneratedImage]: ...

    def metadata(self) -> dict[str, Any]: ...
