"""Offline checks; these do NOT substitute for a live Triton sanity check."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import tritonclient
from google.protobuf import text_format
from transformers import AutoTokenizer

from check_export import check_export
from encoder import SentenceEncoder
from preprocessing import TextPreprocessor
from settings import MAX_BATCH, ONNX_PATH, ROOT, SEQ_LEN, TOKENIZER_DIR


def check_configs(session):
    # Load the generated protobuf definitions without requiring the gRPC client.
    proto_path = Path(tritonclient.__path__[0]) / "grpc" / "model_config_pb2.py"
    spec = importlib.util.spec_from_file_location("triton_model_config", proto_path)
    proto = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proto)
    configs = {}
    for name in ("text_preprocess", "text_encoder", "ensemble"):
        path = ROOT / "model_repository" / name / "config.pbtxt"
        cfg = text_format.Parse(path.read_text(), proto.ModelConfig())
        assert cfg.name == name and cfg.max_batch_size == MAX_BATCH
        assert (path.parent / "1").is_dir()
        assert not cfg.HasField("dynamic_batching")
        configs[name] = cfg
    enc = configs["text_encoder"]
    assert enc.platform == "onnxruntime_onnx"
    assert len(enc.instance_group) == 1
    assert enc.instance_group[0].kind == proto.ModelInstanceGroup.KIND_CPU
    assert enc.instance_group[0].count == 1
    for actual, expected in zip(session.get_inputs(), enc.input, strict=True):
        assert actual.name == expected.name
        assert actual.shape[1:] == list(expected.dims)
        assert actual.type == "tensor(int64)" and expected.data_type == proto.TYPE_INT64
    output = session.get_outputs()[0]
    assert output.name == enc.output[0].name == "EMBEDDING"
    assert output.shape[1:] == list(enc.output[0].dims) == [384]
    assert output.type == "tensor(float)" and enc.output[0].data_type == proto.TYPE_FP32
    pre = configs["text_preprocess"]
    ens = configs["ensemble"]
    assert pre.input[0] == ens.input[0]
    signature = lambda tensors: [(x.name, x.data_type, list(x.dims)) for x in tensors]
    assert signature(pre.output) == signature(enc.input)
    assert list(ens.output) == list(enc.output)
    steps = ens.ensemble_scheduling.step
    assert len(steps) == 2
    for step in steps:
        cfg = configs[step.model_name]
        assert step.model_version == 1
        assert dict(step.input_map) == {x.name: x.name for x in cfg.input}
        assert dict(step.output_map) == {x.name: x.name for x in cfg.output}
    assert (ROOT / "model_repository" / "ensemble" / "1" / ".gitkeep").exists()


def main():
    torch.set_num_threads(2)
    texts = [
        "Machine learning turns data into useful representations.",
        "", "Привет, мир! 🌍", "padding and truncation " * 200,
    ]
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    reference = tokenizer(
        texts, padding="max_length", max_length=SEQ_LEN,
        truncation=True, return_tensors="np", return_token_type_ids=False,
    )
    inputs = TextPreprocessor(TOKENIZER_DIR)(texts)
    np.testing.assert_array_equal(reference["input_ids"], inputs["TOKEN_IDS"])
    np.testing.assert_array_equal(reference["attention_mask"], inputs["ATTENTION_MASK"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ONNX_PATH), options, providers=["CPUExecutionProvider"])
    check_configs(session)
    model = SentenceEncoder().cpu().float().eval()
    results = []
    with torch.inference_mode():
        for batch in (1, 4):
            data = {k: v[:batch] for k, v in inputs.items()}
            pt = model(*(torch.from_numpy(data[k]) for k in ("TOKEN_IDS", "ATTENTION_MASK"))).numpy()
            error = check_export(session, data, pt)
            norms = np.linalg.norm(pt, axis=1)
            np.testing.assert_allclose(norms, np.ones(batch), atol=1e-5)
            results.append({"batch": batch, "max_abs_error": error, "shape": list(pt.shape)})
    record = {
        "config_protobuf_parse_and_contracts": True,
        "tokenizer_parity_with_transformers": True,
        "text_cases": ["English", "empty", "Unicode", "truncation"],
        "l2_normalization": True, "checks": results,
        "live_triton_test": False,
    }
    (ROOT / "report" / "local_metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
