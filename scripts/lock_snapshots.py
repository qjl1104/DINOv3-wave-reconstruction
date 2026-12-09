"""定稿数据快照只读锁与 SHA-256 指纹账本管理工具。

用于保护不进 Git 的关键本地定稿产物（如 review_20261209、管线更新前备份、双目标定参数）：
1. 在文件系统层施加只读属性（Read-Only），防止实验脚本误覆写；
2. 将定稿文件的路径、字节大小与 SHA-256 记录到受 Git 跟踪的 snapshots_manifest.json 中；
3. 支持毫秒级状态快检（大小 + 只读位 + 分组完整性）与全量字节哈希核验。

用法：
  .venv_fs/Scripts/python.exe scripts/lock_snapshots.py status
  .venv_fs/Scripts/python.exe scripts/lock_snapshots.py verify [--hashes]
  .venv_fs/Scripts/python.exe scripts/lock_snapshots.py lock [--record]
  .venv_fs/Scripts/python.exe scripts/lock_snapshots.py unlock --confirm-unlock <相对路径前缀>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = Path(__file__).resolve().with_name("snapshots_manifest.json")

# 受保护的定稿快照分组：(分组名, 根目录相对路径, 文件匹配模式或 None 表示整目录递归)
SNAPSHOT_GROUPS: list[tuple[str, str, str | None]] = [
    ("camera_calibration_params", "camera_calibration/params", "*.npz"),
    ("review_20261209", "wave_modeling/real_run/review_20261209", None),
    ("before_pipeline_update", "wave_modeling/real_run/_before_pipeline_update", None),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_readonly(path: Path) -> bool:
    return (path.stat().st_mode & stat.S_IWRITE) == 0


def set_readonly(path: Path, readonly: bool = True) -> None:
    mode = path.stat().st_mode
    if readonly:
        os.chmod(path, mode & ~stat.S_IWRITE)
    else:
        os.chmod(path, mode | stat.S_IWRITE)


def collect_target_files() -> dict[str, dict]:
    """扫描磁盘上当前存在的受保护目标文件。"""
    entries: dict[str, dict] = {}
    for group_name, rel_dir, pattern in SNAPSHOT_GROUPS:
        base = ROOT / rel_dir
        if not base.exists():
            continue
        files = sorted(base.glob(pattern) if pattern else (p for p in base.rglob("*") if p.is_file()))
        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            entries[rel] = {
                "group": group_name,
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    return dict(sorted(entries.items()))


def load_manifest() -> dict:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"未找到快照指纹账本: {MANIFEST_PATH}（请先运行 lock --record 初始化）")
    with MANIFEST_PATH.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def record_and_lock() -> tuple[int, int]:
    """扫描目标文件，写入账本并全部设为只读。"""
    files = collect_target_files()
    if not files:
        raise RuntimeError("未在本地找到任何可锁定的定稿快照文件")
    manifest = {
        "schema_version": 1,
        "description": "定稿快照与标定参数指纹账本（本地文件设为只读，禁止实验脚本直接覆写）",
        "groups": {name: {"root": rel_dir, "pattern": pat or "**/*"} for name, rel_dir, pat in SNAPSHOT_GROUPS},
        "files": files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    locked = 0
    for rel in files:
        p = ROOT / rel
        if not is_readonly(p):
            set_readonly(p, True)
        locked += 1
    total_bytes = sum(item["size"] for item in files.values())
    return locked, total_bytes


def lock_from_manifest() -> int:
    """依据现有账本校验哈希并补齐只读锁（不修改账本）。"""
    manifest = load_manifest()
    files: dict[str, dict] = manifest.get("files", {})
    locked = 0
    for rel, meta in files.items():
        p = ROOT / rel
        if not p.is_file():
            continue
        actual_hash = sha256_file(p)
        if actual_hash != meta["sha256"]:
            raise ValueError(f"文件已被改动，拒绝直接加锁: {rel}\n  期望: {meta['sha256']}\n  实际: {actual_hash}")
        set_readonly(p, True)
        locked += 1
    return locked


def verify_snapshots(*, check_hashes: bool = False) -> tuple[int, list[str]]:
    """校验本地快照完整性、字节大小、只读锁与（可选）SHA-256。

    返回 (已核验文件数, 错误列表)。若某个快照分组根目录在本地存在，则该分组登记的所有文件均不得缺失。
    """
    if not MANIFEST_PATH.is_file():
        return 0, [f"缺少快照指纹账本: {MANIFEST_PATH.relative_to(ROOT).as_posix()}"]

    manifest = load_manifest()
    groups: dict[str, dict] = manifest.get("groups", {})
    files: dict[str, dict] = manifest.get("files", {})
    present_groups = {
        gname for gname, ginfo in groups.items() if (ROOT / ginfo["root"]).exists()
    }

    checked = 0
    errors: list[str] = []
    for rel, meta in files.items():
        group = meta.get("group", "")
        p = ROOT / rel
        if not p.is_file():
            if group in present_groups:
                errors.append(f"[缺失] 定稿文件丢失: {rel}")
            continue
        checked += 1
        actual_size = p.stat().st_size
        if actual_size != meta["size"]:
            errors.append(f"[篡改] 文件大小变化: {rel} (期望 {meta['size']} B, 实际 {actual_size} B)")
            continue
        if not is_readonly(p):
            errors.append(f"[未锁] 定稿文件失去只读保护: {rel}（请运行 scripts/lock_snapshots.py lock）")
        if check_hashes:
            actual_hash = sha256_file(p)
            if actual_hash != meta["sha256"]:
                errors.append(f"[篡改] SHA-256 不匹配: {rel}\n  期望: {meta['sha256']}\n  实际: {actual_hash}")
    return checked, errors


def unlock_prefix(prefix: str) -> int:
    norm = prefix.replace("\\", "/").strip("/")
    if not norm:
        raise ValueError("必须提供明确的相对路径前缀")
    manifest = load_manifest()
    count = 0
    for rel in manifest.get("files", {}):
        if rel == norm or rel.startswith(norm + "/"):
            p = ROOT / rel
            if p.is_file():
                set_readonly(p, False)
                count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("status", help="查看当前定稿快照保护状态")

    p_verify = sub.add_parser("verify", help="校验定稿快照完整性与只读状态")
    p_verify.add_argument("--hashes", action="store_true", help="逐字节校验全部 SHA-256")

    p_lock = sub.add_parser("lock", help="施加只读保护（加 --record 初始化或更新指纹账本）")
    p_lock.add_argument("--record", action="store_true", help="扫描当前磁盘文件并写入 snapshots_manifest.json")

    p_unlock = sub.add_parser("unlock", help="显式解除指定路径前缀的只读属性")
    p_unlock.add_argument("--confirm-unlock", required=True, metavar="REL_PATH", help="要解锁的相对路径或目录前缀")

    args = parser.parse_args()
    cmd = args.cmd or "status"

    if cmd == "lock":
        if args.record:
            n, total_b = record_and_lock()
            print(f"[已锁定并记录账本] 共 {n} 个文件（{total_b / (1024 * 1024):.1f} MB）→ {MANIFEST_PATH.relative_to(ROOT).as_posix()}")
        else:
            n = lock_from_manifest()
            print(f"[已恢复只读锁] 校验哈希通过并锁定 {n} 个本地文件")
        return 0

    if cmd == "unlock":
        n = unlock_prefix(args.confirm_unlock)
        print(f"[已解锁] 共解除 {n} 个文件的只读属性（前缀: {args.confirm_unlock}）")
        return 0

    check_hashes = getattr(args, "hashes", False)
    checked, errors = verify_snapshots(check_hashes=check_hashes)
    mode_str = "全量 SHA-256 + 只读锁" if check_hashes else "大小 + 只读锁 + 分组完整性"
    if errors:
        print(f"[失败] 定稿快照校验未通过（已检 {checked} 个文件，模式：{mode_str}）：", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"[通过] 定稿快照保护完好（已核验 {checked} 个文件，模式：{mode_str}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
