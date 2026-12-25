import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import time
from datetime import datetime, timezone


def training_finished(adapter_dir: Path, started_at: float) -> bool:
    # train() saves this file AFTER the final adapter, outside checkpoint folders.
    state_file = adapter_dir / "trainer_state.json"
    required = [
        state_file,
        adapter_dir / "adapter_model.safetensors",
        adapter_dir / "adapter_config.json",
        adapter_dir / "tokenizer.json",
    ]
    try:
        if any(not path.is_file() or path.stat().st_mtime < started_at for path in required):
            return False
        state = json.loads(state_file.read_text())
        return state.get("max_steps", 0) > 0 and state.get("global_step", 0) >= state["max_steps"]
    except (OSError, ValueError):
        return False  # A file may still be in the process of being written.


def archive_outputs(output_dir: Path, backup_dir: Path) -> Path:
    backup_dir.mkdir(parents=True, exist_ok=True)
    size = sum(path.stat().st_size for path in output_dir.rglob("*") if path.is_file())
    if shutil.disk_usage(backup_dir).free < size + 100 * 1024**2:
        raise RuntimeError("Insufficient free disk space for the output archive.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = backup_dir / f"bankchat-outputs-{stamp}.tar.gz"
    temporary = archive.with_suffix(".gz.partial")
    with tarfile.open(temporary, "w:gz", compresslevel=1) as tar:
        tar.add(output_dir, arcname=output_dir.name)

    # Read back the compressed data before requesting a stop.
    with tarfile.open(temporary, "r:gz") as tar:
        for member in tar:
            if member.isfile():
                with tar.extractfile(member) as stream:
                    while stream.read(1024**2):
                        pass
    temporary.rename(archive)
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".gz.sha256").write_text(f"{checksum}  {archive.name}\n")
    os.sync()
    print(f"Verified output archive saved at {archive}", flush=True)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/outputs"))
    parser.add_argument("--adapter-dir", type=Path, default=Path("/workspace/outputs/qlora_adapter"))
    parser.add_argument("--backup-dir", type=Path, default=Path("/workspace/backups"))
    args = parser.parse_args()

    from vastai import VastAI

    instance_id = int(os.environ["CONTAINER_ID"])
    client = VastAI(api_key=os.environ["CONTAINER_API_KEY"])
    output_dir = args.output_dir.resolve(strict=True)
    adapter_dir = args.adapter_dir.resolve(strict=True)
    backup_dir = args.backup_dir.resolve()
    if not adapter_dir.is_relative_to(output_dir):
        parser.error("The adapter must be inside the output directory.")
    if backup_dir.is_relative_to(output_dir):
        parser.error("The backup directory must be outside the output directory.")

    started_at = time.time()
    print(f"Watching for a newly completed run in {adapter_dir}", flush=True)
    print(f"After backup, instance {instance_id} will stop and retain its disk.", flush=True)
    while not training_finished(adapter_dir, started_at):
        time.sleep(60)

    archive_outputs(output_dir, backup_dir)
    for attempt in range(1, 7):
        try:
            result = client.stop_instance(id=instance_id)
            if isinstance(result, str):
                result = json.loads(result)
            if isinstance(result, dict) and result.get("success") is True:
                print("Vast accepted the stop request. Disk storage remains billed.", flush=True)
                return
        except Exception:
            # Keep credentials out of logs, including URLs in SDK exception text.
            pass
        print(f"Stop request unconfirmed, attempt {attempt}/6.", flush=True)
        time.sleep(30)
    raise RuntimeError("Outputs are archived, but stopping failed. Stop the instance in Vast.")


if __name__ == "__main__":
    main()
