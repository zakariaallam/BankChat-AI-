import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser
import zipfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".bankchat"
ADAPTER = ROOT / "outputs/qlora_adapter"
TAG = "b13710"
BASE = "Qwen/Qwen2.5-3B-Instruct"


def fetch(name, url, digest=None):
    path = CACHE / name
    if not path.exists():
        temp = path.with_suffix(".part")
        subprocess.run(["curl.exe", "-fL", "--retry", "3", url, "-o", temp], check=True)
        if digest:
            with temp.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch for {name}")
        temp.replace(path)
    return path


def convert_adapter():
    output = CACHE / "bankchat.gguf"
    inputs = [ADAPTER / name for name in ("adapter_model.safetensors", "adapter_config.json")]
    newest = max(path.stat().st_mtime for path in inputs)
    if output.exists() and output.stat().st_mtime >= newest:
        return output
    if json.loads(inputs[1].read_text())["base_model_name_or_path"] != BASE:
        raise ValueError(f"Expected an adapter trained on {BASE}")
    source = fetch("source.zip", f"https://codeload.github.com/ggml-org/llama.cpp/zip/refs/tags/{TAG}")
    with zipfile.ZipFile(source) as archive:
        archive.extractall(CACHE)
    fetch("config.json", f"https://huggingface.co/{BASE}/resolve/main/config.json")
    converter = CACHE / f"llama.cpp-{TAG}/convert_lora_to_gguf.py"
    temp = CACHE / "adapter.tmp.gguf"
    subprocess.run([sys.executable, converter, "--base", CACHE, "--outfile", temp,
                    "--outtype", "f16", ADAPTER], check=True)
    temp.replace(output)
    return output


def main():
    CACHE.mkdir(exist_ok=True)
    adapter = convert_adapter()
    server = CACHE / "llama-server.exe"
    if not server.exists():
        archive = fetch("llama.zip", f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/llama-{TAG}-bin-win-cpu-x64.zip",
                        "bcb60afc6f5d6ef4bb534fc150429d91862a2d1596aa6a7994a03464664593b8")
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(CACHE)
    model = fetch("qwen.gguf", f"https://huggingface.co/{BASE}-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
                  "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d")
    config = yaml.safe_load((ROOT / "configs/dataset_config.yaml").read_text(encoding="utf-8"))
    template = CACHE / "chat.jinja"
    template.write_text(
        "{{ '<|im_start|>system\\n' + " + json.dumps(config["system_prompt"], ensure_ascii=False)
        + " + '<|im_end|>\\n' }}{% for m in messages if m.role != 'system' %}"
        "{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}",
        encoding="utf-8",
    )
    with subprocess.Popen([server, "-m", model, "--lora", adapter, "--alias", "BankChat",
                           "--host", "127.0.0.1", "--port", "8080", "-c", "4096",
                           "--no-repack", "-ub", "128", "-np", "1", "-t", "4",
                           "--chat-template-file", template]) as process:
        url = "http://127.0.0.1:8080/"
        while process.poll() is None:
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:
                    with urlopen(url + "health", timeout=2):
                        webbrowser.open(url)
                    break
                except URLError:
                    continue
        return process.wait()


if __name__ == "__main__":
    sys.exit(main())
