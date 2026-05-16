from __future__ import annotations


def count_parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def complexity_report(model) -> dict:
    return {
        "parameters": count_parameters(model),
    }

