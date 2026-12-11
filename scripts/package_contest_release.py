"""生成隐变量参赛源码包及 SHA-256 清单。"""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

_ROOT = Path(__file__).resolve().parents[1]
_ARCHIVE_ROOT = "hidden-variable"
_TREES = ("client", "server", "algorithm", "scripts")
_TOP_LEVEL = (
    ".env.example", ".gitignore", ".gitattributes", "AGENTS.md",
    "package.json", "package-lock.json", "server.js", "START-NO-TTS.md",
    "start-all.mjs", "start-no-tts.mjs", "start-no-tts.cmd", "start-no-tts.ps1",
    "docs/contest-build.md", "docs/wearable-integration-plan.md", "docs/wearable-policy-benchmark.md",
    "docs/wearable-context-review.md", "docs/support-activity-ranking.md", "docs/wearable-episode-review.md",
)
_EXCLUDED_DIRS = {
    ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".ruff_cache", ".mypy_cache", ".git", ".qoder", "logs", "output", "outputs",
    "dist", "uploads", "datasets", "data", "screenshots", "metrics",
}
_EXCLUDED_SUFFIXES = {
    ".docx", ".pptx", ".pdf", ".log", ".sqlite", ".sqlite3", ".db", ".jsonl", ".csv",
    ".key", ".pem", ".p12", ".pfx", ".pyc", ".tsbuildinfo",
}
_REQUIRED = (
    "package-lock.json", "client/package-lock.json", "server/package-lock.json",
    "client/public/wearable-check-in-demo.html", "client/src/pages/WearableReplay.tsx",
    "client/src/fixtures/after-school-replay.json",
    "algorithm/intervention/wearable_check_in.py", "algorithm/assessment/wearable_context.py",
    "algorithm/tests/test_wearable_check_in.py", "algorithm/requirements-windows.lock.txt",
    "server/prisma/schema.prisma",
    "docs/contest-build.md", "docs/wearable-policy-benchmark.md",
    "scripts/benchmark_wearable_policy.py", "algorithm/assessment/wearable_context_review.py",
    "docs/wearable-context-review.md", "algorithm/intervention/support_activity_ranking.py",
    "docs/support-activity-ranking.md", "scripts/replay_support_activity_ranking.py",
    "docs/wearable-episode-review.md", "algorithm/assessment/wearable_episode_review.py",
)


def _included(path: Path) -> bool:
    return (
        not any(part in _EXCLUDED_DIRS for part in path.parts[:-1])
        and not path.name.lower().startswith(".env")
        and path.suffix.lower() not in _EXCLUDED_SUFFIXES
    )


def write_archive(output: Path) -> int:
    """审核包结构后原子发布文件。"""
    from os import walk

    sources = {Path(name) for name in _TOP_LEVEL if (_ROOT / name).is_file()}
    for tree in _TREES:
        for directory, directories, files in walk(_ROOT / tree):
            directories[:] = [name for name in directories if name not in _EXCLUDED_DIRS]
            for name in files:
                file = Path(directory) / name
                relative = file.relative_to(_ROOT)
                if _included(relative) and not file.is_symlink():
                    sources.add(relative)

    missing = [name for name in _REQUIRED if Path(name) not in sources]
    if missing:
        raise FileNotFoundError("缺少构建输入：" + ", ".join(missing))

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".zip.tmp", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        hashes = {}
        with ZipFile(staging, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for relative in sorted(sources):
                member = f"{_ARCHIVE_ROOT}/{relative.as_posix()}"
                data = (_ROOT / relative).read_bytes()
                archive.writestr(member, data)
                hashes[member] = hashlib.sha256(data).hexdigest()
            archive.writestr(
                f"{_ARCHIVE_ROOT}/SHA256.json",
                json.dumps(hashes, ensure_ascii=False, indent=2) + "\n",
            )
        with ZipFile(staging) as archive:
            for member, expected in hashes.items():
                if hashlib.sha256(archive.read(member)).hexdigest() != expected:
                    raise ValueError(f"打包内容校验失败：{member}")
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)
    return len(sources)


def main() -> None:
    """输出包含可运行离线回放的参赛源码包。"""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_ROOT / "output" / "hidden-variable-contest.zip")
    args = parser.parse_args()
    count = write_archive(args.output)
    print(f"{args.output.resolve()} ({count} files verified)")


if __name__ == "__main__":
    main()

