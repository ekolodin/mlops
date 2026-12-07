"""Run THOP and aggregate manual Conv2d estimates for MobileNetV3 Small."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from thop import profile
from thop.profile import register_hooks
from torch import nn

from encoder import load_encoder
from roofline import a10_roofline_bound, conv_cost
from settings import EMBEDDING_DIM

ROOT = Path(__file__).resolve().parent
PREPROCESS_DIR = ROOT / "model_repository" / "preprocess" / "1"
sys.path.insert(0, str(PREPROCESS_DIR))
from preprocessing import INPUT_SIZE  # noqa: E402

BATCH_SIZES = (4, 32, 128, 512)


def layer_kind(module: nn.Conv2d) -> str:
    if module.groups == module.in_channels == module.out_channels:
        return "depthwise"
    if module.kernel_size == (1, 1):
        return "pointwise_1x1"
    return "spatial_conv"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calculate(report_dir: Path) -> dict[str, object]:
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    encoder, _ = load_encoder()
    encoder.eval()
    example = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)

    activations: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    handles = []
    modules: dict[str, nn.Conv2d] = {}
    for name, module in encoder.named_modules():
        if isinstance(module, nn.Conv2d):
            modules[name] = module

            def record_shapes(mod, inputs, output, layer_name=name):
                activations[layer_name] = (tuple(inputs[0].shape), tuple(output.shape))

            handles.append(module.register_forward_hook(record_shapes))

    with torch.inference_mode():
        embedding = encoder(example)
    for handle in handles:
        handle.remove()
    if embedding.shape != (1, EMBEDDING_DIM):
        raise RuntimeError(f"Ожидали эмбеддинг [1, {EMBEDDING_DIM}], получили {embedding.shape}")
    if set(modules) != set(activations):
        raise RuntimeError("Не все Conv2d получили входные и выходные формы.")

    thop_calls: dict[str, int] = defaultdict(int)
    thop_handles = []
    for module in encoder.modules():
        if type(module) in register_hooks:
            def count_call(_module, _inputs, _output, type_name=type(module).__name__):
                thop_calls[type_name] += 1

            thop_handles.append(module.register_forward_hook(count_call))
    macs, parameters = profile(encoder, inputs=(example,), verbose=False)
    for handle in thop_handles:
        handle.remove()
    summary_rows: list[dict[str, object]] = []
    example_rows: list[dict[str, object]] = []
    kinds = sorted({layer_kind(module) for module in modules.values()})
    for batch_size in BATCH_SIZES:
        grouped = defaultdict(lambda: {"layers": 0, "flops": 0, "traffic_bytes": 0})
        for name, module in modules.items():
            input_shape, output_shape = activations[name]
            cost = conv_cost(
                input_shape=input_shape,
                output_shape=output_shape,
                weight_shape=tuple(module.weight.shape),
                groups=module.groups,
                batch_size=batch_size,
            )
            row = grouped[layer_kind(module)]
            row["layers"] += 1
            row["flops"] += cost.flops
            row["traffic_bytes"] += cost.traffic_bytes

            if name.endswith("conv_head"):
                example_rows.append(
                    {
                        "layer": name,
                        "input_shape_per_sample": str(input_shape[1:]),
                        "output_shape_per_sample": str(output_shape[1:]),
                        "batch_size": batch_size,
                        "flops": cost.flops,
                        "traffic_bytes": cost.traffic_bytes,
                        "flop_per_byte": f"{cost.arithmetic_intensity:.6f}",
                        "a10_bound": a10_roofline_bound(cost.arithmetic_intensity),
                    }
                )

        for kind in kinds:
            row = grouped[kind]
            intensity = row["flops"] / row["traffic_bytes"]
            summary_rows.append(
                {
                    "layer_type": kind,
                    "layer_count": row["layers"],
                    "batch_size": batch_size,
                    "flops": row["flops"],
                    "traffic_bytes": row["traffic_bytes"],
                    "flop_per_byte": f"{intensity:.6f}",
                    "a10_bound": a10_roofline_bound(intensity),
                }
            )

    _write_csv(report_dir / "roofline.csv", summary_rows)
    if example_rows:
        _write_csv(report_dir / "roofline_example.csv", example_rows)
    result = {
        "thop_macs": int(macs),
        "thop_flops_as_2_macs": int(macs * 2),
        "thop_parameters": int(parameters),
        "thop_executed_registered_module_calls": dict(sorted(thop_calls.items())),
        "thop_unregistered_module_types": sorted(
            {type(module).__name__ for module in encoder.modules() if type(module) not in register_hooks}
        ),
        "thop_scope_note": (
            "Default THOP hooks are applied only to executed registered modules. "
            "Hardswish/Hardsigmoid, BatchNormAct2d wrappers and residual additions are not counted. "
            "The final classifier is bypassed by pre_logits=True."
        ),
        "manual_conv2d_layer_count": len(modules),
        "manual_conv2d_types": {kind: sum(layer_kind(m) == kind for m in modules.values()) for kind in kinds},
        "representative_layer": next((name for name in modules if name.endswith("conv_head")), None),
        "roofline_ridge_point_fp32_flop_per_byte": 31.2e12 / 600e9,
        "batch_sizes": list(BATCH_SIZES),
        "theoretical_only": True,
    }
    (report_dir / "roofline_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"THOP: {macs:,} MACs, {macs * 2:,} FLOPs, {parameters:,} параметров")
    print(f"Ручной анализ Conv2d: {len(modules)} слоёв; таблица — {report_dir / 'roofline.csv'}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path, default=ROOT / "report")
    args = parser.parse_args()
    calculate(args.report_dir)


if __name__ == "__main__":
    main()
