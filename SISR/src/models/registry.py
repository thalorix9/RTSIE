from __future__ import annotations

from .rt_sie_lite_12m.network import RTSIELite12M


MODEL_REGISTRY = {
    "rtsie_lite_12m": RTSIELite12M,
    "rtsie_lite_12m_balance": RTSIELite12M,
    "rtsie_fast_ms": RTSIELite12M,
    "rtsie_quality_15ms": RTSIELite12M,
}


def build_model(name: str, **kwargs):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model: {name}")
    return MODEL_REGISTRY[name](**kwargs)
