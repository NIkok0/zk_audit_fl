"""Compare two complete FP32 batches against a fixed PyTorch CPU run."""

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import MNIST
from torchvision.transforms import functional as transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.fl.models import create_mnist_cnn


def write_array(path, tensor):
    tensor.detach().cpu().numpy().astype("<f4").tofile(path)


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def flatten(tensors):
    return torch.cat([tensor.detach().flatten().cpu() for tensor in tensors])


def compare(actual, expected):
    expected = expected.detach().cpu().numpy()
    delta = np.abs(actual - expected)
    return {
        "max_abs": float(np.max(delta)),
        "rmse": float(np.sqrt(np.mean(delta.astype(np.float64) ** 2))),
        "within_limit": bool(np.allclose(actual, expected, rtol=1e-4, atol=3e-6)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    model = create_mnist_cnn().to(dtype=torch.float32)
    lr, mu, wd = 0.01, 0.9, 0.001
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=mu,
        weight_decay=wd,
        foreach=False,
        fused=False,
    )
    dataset = MNIST(args.dataset_dir, train=True, download=False)
    tool = str(args.tool.resolve())
    report = {
        "torch": torch.__version__,
        "device": "cpu",
        "dataset": "MNIST train",
        "rtol": 1e-4,
        "atol": 3e-6,
        "batches": [],
    }
    current_parameters = flatten(model.parameters())
    current_momentum = None
    for batch, indices in enumerate(((0, 1), (2, 3))):
        folder = args.output / f"batch-{batch}"
        folder.mkdir()
        samples = [
            {
                "index": i,
                "pixels": dataset.data[i].flatten().tolist(),
                "label": int(dataset.targets[i]),
            }
            for i in indices
        ]
        context = {
            "run_id": list(b"zk-audit-fp32-reference-mnist-01"),
            "round_id": 1,
            "client_id": 0,
            "batch_index": batch,
            "parent": [0] * 32,
            "batch": [0] * 32,
            "learning_rate_bits": bits(lr),
            "momentum_bits": bits(mu),
            "weight_decay_bits": bits(wd),
        }
        context["run_id"] += [0] * (32 - len(context["run_id"]))
        (folder / "context.json").write_text(json.dumps(context))
        (folder / "samples.json").write_text(json.dumps(samples))
        write_array(folder / "parameters.f32", current_parameters)
        if current_momentum is not None:
            write_array(folder / "momentum.f32", current_momentum)
        job = folder / "job.bin"
        result = folder / "native"
        subprocess.run([tool, "pack", folder, job], check=True)
        subprocess.run([tool, "native", job, result], check=True)

        inputs = torch.stack(
            [
                transforms.normalize(
                    dataset.data[i].unsqueeze(0).float() / 255, [0.1307], [0.3081]
                )
                for i in indices
            ]
        )
        labels = dataset.targets[list(indices)]
        optimizer.zero_grad()
        logits = model(inputs)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        gradients = flatten(p.grad for p in model.parameters())
        optimizer.step()
        parameters = flatten(model.parameters())
        momentum = flatten(
            optimizer.state[p]["momentum_buffer"] for p in model.parameters()
        )
        statement = json.loads((result / "statement.json").read_text())
        metrics = {
            "logits": compare(
                np.fromfile(result / "logits.f32", dtype="<f4").reshape(2, 10), logits
            ),
            "cross_entropy": compare(
                np.float32(
                    struct.unpack("<f", struct.pack("<I", statement["loss_bits"]))[0]
                ),
                loss,
            ),
        }
        names = {name: tuple(t.shape) for name, t in model.named_parameters()}
        for name, expected in (
            ("gradients", gradients),
            ("parameters", parameters),
            ("momentum", momentum),
        ):
            actual = np.fromfile(result / f"{name}.f32", dtype="<f4")
            metrics[name] = compare(actual, expected)
            offset = 0
            layers = {}
            for tensor_name, shape in names.items():
                end = offset + int(np.prod(shape))
                layers[tensor_name] = compare(actual[offset:end], expected[offset:end])
                offset = end
            metrics[name]["per_parameter_tensor"] = layers
        report["batches"].append({"indices": list(indices), **metrics})
        current_parameters = torch.from_numpy(
            np.fromfile(result / "parameters.f32", dtype="<f4")
        )
        current_momentum = torch.from_numpy(
            np.fromfile(result / "momentum.f32", dtype="<f4")
        )
    first, second = [
        json.loads((args.output / f"batch-{batch}/native/statement.json").read_text())
        for batch in range(2)
    ]
    report["state_chain_matches"] = first["result"] == second["parent"]
    report["passed"] = report["state_chain_matches"] and all(
        value["within_limit"]
        and all(
            m["within_limit"] for m in value.get("per_parameter_tensor", {}).values()
        )
        for batch in report["batches"]
        for value in batch.values()
        if isinstance(value, dict)
    )
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {"passed": report["passed"], "report": str(args.output / "comparison.json")}
        )
    )
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
