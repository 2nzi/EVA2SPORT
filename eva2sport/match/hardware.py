"""
Adaptation à la machine : GPU (précision, taille du modèle SAM2) et ffmpeg

Cas visés : GPU de datacenter loués (A100/L4/T4 sur Onyxia, Colab...), GPU de
bureau, et CPU en dernier recours.
"""

import shutil
from functools import lru_cache
from typing import Optional


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    """ffmpeg du système, sinon celui fourni par le paquet pip ``imageio-ffmpeg`` (pas besoin de sudo)"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("❌ ffmpeg introuvable : `pip install imageio-ffmpeg` "
                           "ou installez ffmpeg sur la machine") from e


def gpu_profile(device: Optional[str] = None) -> dict:
    """
    Réglages selon le GPU

    - précision : bfloat16 sur les GPU récents (Ampere et +, capacité ≥ 8.0),
      float16 sur les plus anciens (T4, V100, RTX 20xx) qui n'ont pas le bf16
    - modèle SAM2 : large si ≥ 20 Go, base_plus si ≥ 12 Go (T4 16 Go), small si
      ≥ 6 Go, tiny sinon ou sur CPU
    """
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return {"device": "cpu", "name": "CPU", "vram_gb": 0.0, "autocast_dtype": None,
                "sam2_model": "tiny"}
    idx = torch.device(device).index or 0
    props = torch.cuda.get_device_properties(idx)
    vram = props.total_memory / 1024 ** 3
    major = props.major
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    if major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if vram >= 20:
        size = "large"
    elif vram >= 12:
        size = "base_plus"
    elif vram >= 6:
        size = "small"
    else:
        size = "tiny"
    return {"device": str(device), "name": props.name, "vram_gb": round(vram, 1),
            "capability": f"{props.major}.{props.minor}", "autocast_dtype": dtype, "sam2_model": size}
