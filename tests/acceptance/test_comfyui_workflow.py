"""CPU tests for the ComfyUI Wan 2.2 I2V-A14B + pixel-LoRA workflow graph."""

from __future__ import annotations

from spritefxgen.providers.comfyui import build_workflow


def test_comfyui_pixel_workflow_graph():
    settings = {
        "high_unet": "high.gguf",
        "low_unet": "low.gguf",
        "high_lora": "steps_high.safetensors",
        "low_lora": "steps_low.safetensors",
        "adapter": "pixel_adapter.safetensors",
        "clip": "umt5.safetensors",
        "vae": "wan_vae.safetensors",
        "steps": 4,
        "cfg": 1.1,
        "shift": 5.0,
    }
    graph = build_workflow(
        settings,
        image_name="sprite.png",
        prompt="walking in place",
        seed=7,
        width=832,
        height=480,
        length=45,
        motion=1.15,
    )

    assert graph["1"]["class_type"] == "UnetLoaderGGUF"
    assert graph["1"]["inputs"]["unet_name"] == "high.gguf"
    assert graph["5"]["inputs"]["unet_name"] == "low.gguf"
    assert graph["2"]["inputs"]["lora_name"] == "steps_high.safetensors"
    assert graph["6"]["inputs"]["lora_name"] == "steps_low.safetensors"
    assert graph["3"]["inputs"]["lora_name"] == "pixel_adapter.safetensors"
    assert graph["7"]["inputs"]["lora_name"] == "pixel_adapter.safetensors"

    painter = graph["14"]
    assert painter["class_type"] == "PainterI2V"
    assert painter["inputs"]["width"] == 832
    assert painter["inputs"]["height"] == 480
    assert painter["inputs"]["length"] == 45
    assert painter["inputs"]["motion_amplitude"] == 1.15
    assert painter["inputs"]["start_image"] == ["13", 0]

    high = graph["15"]
    low = graph["16"]
    assert high["inputs"]["start_at_step"] == 0
    assert high["inputs"]["end_at_step"] == 2
    assert high["inputs"]["return_with_leftover_noise"] == "enable"
    assert low["inputs"]["start_at_step"] == 2
    assert low["inputs"]["end_at_step"] == 4
    assert low["inputs"]["latent_image"] == ["15", 0]
    assert high["inputs"]["steps"] == 4 and low["inputs"]["steps"] == 4
    assert high["inputs"]["cfg"] == 1.1
    assert graph["4"]["inputs"]["shift"] == 5.0
    assert graph["8"]["inputs"]["shift"] == 5.0
    assert graph["18"]["class_type"] == "SaveImage"
