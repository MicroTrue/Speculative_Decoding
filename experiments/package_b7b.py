"""Build a deterministic, source-only M0 handoff with six validation prompts."""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "configs/b7b/validation.jsonl", "configs/model-pair.json",
    "decoding/cached.py", "decoding/greedy.py", "decoding/optimized.py",
    "evaluation/b7b_benchmark.py", "evaluation/smoke.py",
    "models/prepare_models.py", "models/runtime.py", "requirements-lock-linux.txt",
    "tests/test_b7b.py", "tests/test_cached.py",
    "results/reports/b7b-speculative-decoding-optimization.md",
)


def main():
    archive = ROOT / "results/b7b-member-a.zip"
    contents = {name: (ROOT/name).read_bytes() for name in FILES}
    contents["README.md"] = contents[FILES[-1]]
    contents["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {path}\n"
        for path, data in contents.items()).encode()
    with ZipFile(archive, "w") as out:
        for name, data in contents.items():
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            out.writestr(info, data, compress_type=ZIP_DEFLATED)
    with ZipFile(archive) as check:
        assert set(check.namelist()) == set(contents)
        for name, data in contents.items():
            assert check.read(name) == data
    print(hashlib.sha256(archive.read_bytes()).hexdigest(), archive)


if __name__ == "__main__":
    main()
