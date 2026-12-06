"""Prepare accepted Python solutions from a pinned pre-LiveCodeBench CodeContests training shard."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

REVISION = "802411c3010cb00d1b05bad57ca77365a3c699d6"
SHARD = "train-00000-of-00039-e991a271dbfa9925.parquet"


def prepare(shard, output):
    import pyarrow.parquet as pq

    with shard.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "950bfdefde1f274edf93963e7e23c93ab16034de344aa7b7c32d14145e8d5232"
        ):
            raise ValueError("wrong accepted-solution shard")
    par = pq.ParquetFile(shard)
    seen = set()
    with tempfile.TemporaryFile(mode="w+b", dir=output.parent) as spool:
        offsets = []
        for batch in par.iter_batches(
            columns=["name", "description", "solutions"], batch_size=8
        ):
            for item in batch.to_pylist():
                for lang, answer in zip(
                    item["solutions"]["language"], item["solutions"]["solution"]
                ):
                    if lang != 3 or not answer.strip() or len(answer.encode()) > 16000:
                        continue
                    prompt = (
                        item["description"].strip()
                        + "\nReturn a complete solution in a single Python code block."
                    )
                    key = hashlib.sha256((prompt + "\0" + answer).encode()).digest()
                    if key in seen:
                        continue
                    seen.add(key)
                    line = (
                        json.dumps(
                            dict(
                                task_id="codecontests/" + item["name"],
                                prompt=prompt,
                                chat=True,
                                response="```python\n" + answer.strip() + "\n```",
                            )
                        )
                        + "\n"
                    ).encode()
                    offsets.append(
                        (hashlib.sha256(line).digest(), spool.tell(), len(line))
                    )
                    spool.write(line)
        with output.open("xb") as dst:
            for _, offset, size in sorted(offsets):
                spool.seek(offset)
                dst.write(spool.read(size))
    return len(seen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(prepare(a.shard, a.output))
