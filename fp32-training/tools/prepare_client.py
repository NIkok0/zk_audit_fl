"""Prepare and optionally prove a complete client epoch from its server plan."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path, required=True)
    parser.add_argument("--membership-program", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--initial-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segment-po2", type=int, default=20)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    output = args.output.resolve()
    output.mkdir()
    tool = str(args.tool.resolve())

    def call(*arguments):
        subprocess.run([tool, *arguments], check=True)

    plan = json.loads(args.plan.read_text())
    registered = json.loads(args.registration.read_text())
    size = plan["batch_size"]
    count = plan["enrollment"]["sample_count"]
    if not 1 <= size <= 128 or len(registered) != count or not plan["epochs"]:
        raise ValueError("invalid registration or batch schedule")
    if any(sorted(epoch) != list(range(count)) for epoch in plan["epochs"]):
        raise ValueError("incomplete or duplicate epoch slots")
    initial = args.initial_model.read_bytes()
    parent = list(hashlib.sha256(b"zk-audit-fl/fp32-state/v1\0" + initial).digest())
    if parent != plan["initial_state"]:
        raise ValueError("initial model differs from the server plan")

    batches = [
        epoch[start : start + size]
        for epoch in plan["epochs"]
        for start in range(0, count, size)
    ]
    previous = None
    receipts = []
    for batch_index, slots in enumerate(batches):
        directory = output / f"batch-{batch_index}"
        directory.mkdir()
        context = {
            key: plan[key]
            for key in (
                "run_id",
                "round_id",
                "learning_rate_bits",
                "momentum_bits",
                "weight_decay_bits",
            )
        }
        context.update(
            client_id=plan["enrollment"]["client_id"],
            batch_index=batch_index,
            parent=parent,
            batch=[0] * 32,
        )
        (directory / "context.json").write_text(json.dumps(context))
        (directory / "samples.json").write_text(
            json.dumps([registered[slot] for slot in slots])
        )
        if previous is None:
            (directory / "parameters.f32").write_bytes(initial)
        else:
            shutil.copyfile(previous / "parameters.f32", directory / "parameters.f32")
            if (previous / "momentum.f32").exists():
                shutil.copyfile(previous / "momentum.f32", directory / "momentum.f32")
        job = directory / "job.bin"
        member = directory / "member.bin"
        native = directory / "native"
        statement = directory / "statement.json"
        call("pack", directory, job)
        call(
            "pack-member",
            job,
            args.registration.resolve(),
            args.dataset_version,
            member,
        )
        call("member-statement", member, statement)
        call("native", job, native)
        verified_shape = json.loads(statement.read_text())
        if (
            verified_shape["enrollment"] != plan["enrollment"]
            or verified_shape["training"]["parent"] != parent
        ):
            raise ValueError("local enrollment or state differs from the server plan")
        parent = verified_shape["training"]["result"]
        previous = native
        if not args.prepare_only:
            work = directory / "checkpoint"
            work.mkdir()
            call(
                "member-checkpoint",
                args.membership_program.resolve(),
                member,
                work,
                str(args.segment_po2),
            )
            receipts.append(str(work / "receipt.bin"))
    final_model = output / "model.f32"
    shutil.copyfile(previous / "parameters.f32", final_model)
    if not args.prepare_only:
        (output / "submission.json").write_text(
            json.dumps(
                {"receipts": receipts, "final_model": str(final_model)}, indent=2
            )
        )


if __name__ == "__main__":
    main()
