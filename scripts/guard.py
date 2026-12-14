"""项目统一防错守护脚本（Git 卫生 + 静态致命错误 + 定稿快照锁 + 并行回归单测 + 论文物理指标契约）。

日常提交与自检（约 5 秒）：
  .venv_fs/Scripts/python.exe scripts/guard.py
Git pre-commit 钩子调用：
  .venv_fs/Scripts/python.exe scripts/guard.py --staged
深度核验（含全量快照 SHA-256 + 论文定稿物理指标逐项断言，约 45 秒）：
  .venv_fs/Scripts/python.exe scripts/guard.py --golden
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lock_snapshots import verify_snapshots  # noqa: E402

MAX_STAGED_BYTES = 2 * 1024 * 1024  # 2 MB
FORBIDDEN_EXTENSIONS = {
    ".pkl", ".pt", ".pth", ".npz", ".npy", ".safetensors", ".onnx",
    ".bmp", ".mp4", ".avi", ".zip", ".tar", ".gz", ".rar", ".7z",
}
MIN_EXPECTED_TESTS = {"particle_processing": 34, "wave_modeling": 50, "visual_wave": 37, "DINOv3": 7}

# 已知安全的静态检查豁免项：(相对路径, 规则码, 符号片段)
# run_benchmarks.py:540 因外层循环末尾 `del dino, pix` 触发 ruff F821 保守假阳性（同步调用发生在 del 之前）
KNOWN_RUFF_ALLOWLIST = {
    ("wave_modeling/visual_wave/run_benchmarks.py", "F821", "`dino`"),
    ("wave_modeling/visual_wave/run_benchmarks.py", "F821", "`pix`"),
}

CORE_RUFF_TARGETS = [
    "run_full_pipeline.py",
    "inspect_app.py",
    "scripts",
    "wave_modeling",
    "DINOv3",
    "particle_processing/02c_detection_v3_localmax.py",
    "particle_processing/02c_detection_v3_hires_exp.py",
    "particle_processing/03b_tracker_appearance.py",
    "particle_processing/clean_tracks_jumpcut.py",
    "particle_processing/rematch_rectified.py",
    "particle_processing/rematch_dino_common.py",
    "particle_processing/rematch_dino_v2.py",
    "particle_processing/stereo_continuity.py",
    "particle_processing/audit_stereo_selection.py",
    "particle_processing/archive_pairs.py",
    "particle_processing/detection_output.py",
    "particle_processing/frame_identity.py",
    "particle_processing/sweep_cache.py",
    "particle_processing/thin_detections.py",
    "particle_processing/thin_density_sweep.py",
    "particle_processing/thin_tracks_density_sweep.py",
    "particle_processing/track_sustech_markers.py",
    "particle_processing/reconstruct_sustech_tracks.py",
    "particle_processing/test_stereo_regressions.py",
]


def _git_lines(*args: str) -> list[str]:
    out = subprocess.check_output(["git", args[0], "-z", *args[1:]], cwd=ROOT)
    return [os.fsdecode(path) for path in out.split(b"\0") if path]


def _index_blob(rel: str) -> bytes:
    return subprocess.check_output(["git", "cat-file", "blob", f":{rel}"], cwd=ROOT)


def _index_sizes(paths):
    if not paths:
        return {}
    names = b"".join(os.fsencode(":" + p) + b"\0" for p in paths)
    values = subprocess.check_output(["git", "cat-file", "-z", "--batch-check=%(objectsize)"],
                                     input=names, cwd=ROOT).splitlines()
    if len(values) != len(paths) or any(not item.isdigit() for item in values):
        raise RuntimeError("无法读取完整暂存对象列表")
    return dict(zip(paths, map(int, values)))


def check_git_hygiene(staged_only: bool) -> list[str]:
    """拦截未跟踪的新 .py 模块、误暂存的大文件与二进制产物。"""
    errors: list[str] = []

    untracked_py = _git_lines("ls-files", "--others", "--exclude-standard", "*.py")
    if untracked_py:
        joined = ", ".join(untracked_py[:8])
        errors.append(
            f"发现未纳入 Git 跟踪的 Python 文件（防止漏 git add 新模块）：{joined} "
            "（正式代码请 git add，临时草稿请移入 .ref_extract/ 或清理）"
        )

    staged = _git_lines("diff", "--cached", "--name-only", "--diff-filter=ACMR")
    deleted = _git_lines("diff", "--cached", "--name-only", "--diff-filter=D")
    if "scripts/snapshots_manifest.json" in deleted:
        errors.append("禁止删除定稿快照指纹账本 scripts/snapshots_manifest.json")

    candidates = _index_sizes(staged)
    if not staged_only:
        for rel in _git_lines("diff", "--name-only", "--diff-filter=ACMR"):
            p = ROOT / rel
            if p.is_file():
                candidates[rel] = max(p.stat().st_size, candidates.get(rel, 0))
    for rel, size in candidates.items():
        ext = Path(rel).suffix.lower()
        if ext in FORBIDDEN_EXTENSIONS:
            errors.append(f"禁止提交二进制/实验产物文件: {rel} (后缀 {ext})")
        if size > MAX_STAGED_BYTES:
            errors.append(f"暂存文件超过 2 MB 上限 ({size / (1024 * 1024):.2f} MB): {rel}")
    return errors


def _find_ruff() -> str | None:
    exe_dir = Path(sys.executable).resolve().parent
    for name in ("ruff.exe", "ruff"):
        candidate = exe_dir / name
        if candidate.is_file():
            return str(candidate)
    return shutil.which("ruff")


def check_static_errors(staged_only: bool) -> tuple[str, list[str]]:
    """AST 全量语法校验 + Ruff 核心致命缺陷扫描（仅查 E9/F63/F7/F82，绝不格式化代码）。"""
    errors: list[str] = []

    tracked_py = _git_lines("ls-files", "*.py")
    staged_py = [f for f in _git_lines("diff", "--cached", "--name-only", "--diff-filter=ACMR") if f.endswith(".py")]
    modified_py = [f for f in _git_lines("diff", "--name-only") if f.endswith(".py")]
    ast_targets = staged_py if staged_only else tracked_py
    if staged_only and modified_py:
        print("[提示] 存在未暂存 Python 修改，回归测试和 Ruff 使用工作树，暂存内容另查 AST。")
        partial = sorted(set(staged_py).intersection(modified_py))
        if partial:
            print("[提示] 部分暂存，两个版本不同：" + ", ".join(partial))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for rel in ast_targets:
            p = ROOT / rel
            if not staged_only and not p.is_file():
                continue
            try:
                ast.parse(_index_blob(rel) if staged_only else p.read_bytes(), filename=rel)
            except SyntaxError as exc:
                errors.append(f"[语法错误] {rel}:{exc.lineno}:{exc.offset}: {exc.msg}")

    if errors:
        return f"AST ({len(ast_targets)} 文件)", errors

    ruff_bin = _find_ruff()
    if not ruff_bin:
        return f"AST ({len(ast_targets)} 文件，未安装 ruff)", errors

    changed_py = [
        f for f in dict.fromkeys(staged_py + modified_py)
        if (ROOT / f).is_file() and not f.startswith(("Liu/", "DINOv3/_archive/"))
    ]
    targets = list(dict.fromkeys(CORE_RUFF_TARGETS + changed_py))
    cmd = [
        ruff_bin, "check",
        "--select", "E9,F63,F7,F82",
        "--exclude", "DINOv3/_archive,Liu",
        "--output-format", "json",
        *targets,
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        try:
            diagnostics = json.loads(proc.stdout)
        except json.JSONDecodeError:
            errors.append(f"[Ruff 异常] {proc.stderr or proc.stdout}")
            return "AST + Ruff", errors
        for item in diagnostics:
            rel_file = Path(item["filename"]).resolve().relative_to(ROOT).as_posix()
            code = item.get("code") or "SYNTAX"
            msg = item.get("message", "")
            if any(rel_file == af and code == ac and asym in msg for af, ac, asym in KNOWN_RUFF_ALLOWLIST):
                continue
            row = item.get("location", {}).get("row", "?")
            col = item.get("location", {}).get("column", "?")
            errors.append(f"[静态致命错误 {code}] {rel_file}:{row}:{col}: {msg}")

    return f"AST ({len(ast_targets)} 文件) + Ruff 致命规则", errors


def suite_errors(counts):
    return [f"[单测缺失: {name}] 实际 {counts.get(name, 0)} < 期望下限 {minimum}"
            for name, minimum in MIN_EXPECTED_TESTS.items() if counts.get(name, 0) < minimum]


def run_regression_tests() -> tuple[int, list[str]]:
    """并行隔离运行 4 个模块的回归测试套件。"""
    # Each directory owns only its immediate files. Recursive discovery from
    # wave_modeling also loads the entire visual_wave suite a second time.
    suites = []
    for folder in ("particle_processing", "wave_modeling", "wave_modeling/visual_wave", "DINOv3"):
        modules = sorted((ROOT / folder).glob("test_*.py"))
        if folder == "DINOv3":
            modules.append(ROOT / folder / "_test_dense_cache.py")
        if modules:
            names = [".".join(path.relative_to(ROOT).with_suffix("").parts) for path in modules]
            suites.append((Path(folder).name, [sys.executable, "-m", "unittest", *names]))
    env = dict(
        os.environ,
        PYTHONIOENCODING="utf-8",
        STREAMLIT_LOGGER_LEVEL="error",
    )

    def _run_one(name: str, cmd: list[str]) -> tuple[str, int, int, str]:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        m = re.search(r"Ran (\d+) tests?", combined)
        count = int(m.group(1)) if m else 0
        return name, proc.returncode, count, combined.strip()

    counts = {}
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=max(len(suites), 1)) as pool:
        futures = [pool.submit(_run_one, name, cmd) for name, cmd in suites]
        for fut in as_completed(futures):
            name, code, count, output = fut.result()
            counts[name] = count
            if code != 0:
                errors.append(f"[单测失败: {name}]\n{output}")
            elif count == 0:
                errors.append(f"[单测空跑: {name}] 未发现任何可执行测试用例")

    print("  " + " | ".join(f"{k}={counts.get(k, 0)}" for k in MIN_EXPECTED_TESTS))
    return sum(counts.values()), errors + suite_errors(counts)


def metric_errors(checks):
    return [f"[金标准漂移] {label}: 实际={actual}, 定稿期望={expected} (±{tol})"
            for label, actual, expected, tol in checks
            if not math.isfinite(actual) or abs(actual - expected) > tol]


def check_golden_metrics() -> tuple[str, list[str]]:
    """对 2026-12-09 定稿 3D 轨迹执行论文金标准物理指标契约核对。"""
    golden_pkl = ROOT / "wave_modeling/real_run/review_20261209/trajectories_3d.pkl"
    if not golden_pkl.is_file():
        return "跳过（本地无 review_20261209 定稿轨迹）", [f"未找到定稿轨迹: {golden_pkl}"]

    import numpy as np
    wm_dir = str(ROOT / "wave_modeling")
    if wm_dir not in sys.path:
        sys.path.insert(0, wm_dir)
    from diag_hovmoller_xcorr import F_WAVE, compute_cross_spectral, peak_freq_interp
    from eval_tracks import MIN_SEP, NEAR_SEP, _regrid_uniform
    from eval_c_block_bootstrap import clusters_from_ids
    from particle_processing.archive_pairs import load_pair
    from run_real_pinn import FPS, pca_plane_coords

    raw, ids = load_pair(golden_pkl, "_ids")
    included = [i for i, t in enumerate(raw) if len(t) >= 30]
    tracks = [np.asarray(raw[i], dtype=float) for i in included]
    series = pca_plane_coords(tracks)[0]
    allpts = np.vstack(series)
    eta = allpts[:, 2]
    med = np.median(eta)
    mad = 1.4826 * np.median(np.abs(eta - med))
    thr = 5 * max(mad, 1e-6)
    series = [s[np.abs(s[:, 2] - med) < thr] for s in series]
    groups = clusters_from_ids(ids, [i for i, s in zip(included, series) if len(s)])
    series = [s for s in series if len(s) > 0]
    offsets = np.array([np.median(s[:, 2]) for s in series])
    for s in series:
        s[:, 2] -= np.median(s[:, 2])
    allpts = np.vstack(series)

    pk_f = []
    for s in series:
        fr = np.round(s[:, 3] * FPS).astype(int)
        order = np.argsort(fr)
        fr, et = fr[order], s[order, 2]
        _, uniq = np.unique(fr, return_index=True)
        fr, et = _regrid_uniform(fr[uniq], et[uniq])
        if len(fr) < 100:
            continue
        e = et - et.mean()
        sp = np.abs(np.fft.rfft(e * np.hanning(len(e)), 8192))
        fq = np.fft.rfftfreq(8192, 1 / FPS)
        k = int(np.argmax(sp[1:]) + 1)
        pk_f.append(peak_freq_interp(sp, fq, k))
    pk_f_arr = np.array(pk_f)
    peak_rate = float(np.mean(np.abs(pk_f_arr - F_WAVE) < 0.1))

    # Freeze the published 12-09 estimator as well as its input. Independently
    # run the production harmonic estimator on the same points below.
    cs = compute_cross_spectral(series, min_sep=MIN_SEP, near_sep=NEAR_SEP,
                                cluster_ids=groups, reference_20261209=True)
    if not cs["ok"]:
        return "相速不可辨识", [f"定稿互谱失败: {cs.get('reason', 'unknown')}"]
    eul = cs["euler"]

    checks = [
        ("合格片段数(≥30帧)", len(series), 936, 0),
        ("参考粒子簇数", len(np.unique(groups)), 880, 0),
        ("相位拟合有效簇数", cs["slowness_check"]["n_contributing_groups"], 436, 0),
        ("3D总点数", len(allpts), 375148, 0),
        ("有效观测≥100次", sum(len(s) >= 100 for s in series), 419, 0),
        ("补帧跨度≥100帧", len(pk_f_arr), 427, 0),
        ("主峰命中率", peak_rate, 1.0, 1e-9),
        ("去偏 η std (mm)", float(allpts[:, 2].std()), 28.79, 0.03),
        ("轨迹间偏移 std (mm)", float(offsets.std()), 12.1, 0.1),
        ("互谱有效对数", len(cs["pairs"]["I"]), 89787, 0),
        ("欧拉相速 c_E (mm/s)", float(cs["c_E"]), 1995.67, 0.25),
        ("波长 λ (mm)", float(cs["lam"]), 2526.7, 0.5),
        ("相位残差 RMS (ms)", float(cs["res_rms_E_ms"]), 14.9, 0.15),
        ("欧拉主频 f_E (Hz)", float(eul["f_E"]), 0.7898, 0.0002),
        ("拉格朗日主频 f_L (Hz)", float(cs["f_L"]), 0.7833, 0.0002),
        ("漂移速度 U (mm/s)", float(eul["U_drift"]), 15.8, 0.15),
    ]
    errors = metric_errors(checks)

    current = compute_cross_spectral(series, min_sep=MIN_SEP, near_sep=NEAR_SEP, cluster_ids=groups)
    if not current["ok"] or current["frequency_method"] != "harmonic_doppler":
        return "连续谐波测速不可用", errors + [f"生产测速失败: {current.get('reason', current['status'])}"]
    errors += metric_errors([
        ("连续谐波有效簇数", current["slowness_check"]["n_contributing_groups"], 435, 0),
        ("连续谐波有效对数", len(current["pairs"]["I"]), 89436, 0),
        ("连续谐波相速 (mm/s)", current["c_E"], 1995.11, 0.25),
        ("连续谐波波长 (mm)", current["lam"], 2527.34, 0.5),
        ("连续谐波相位残差 RMS (ms)", current["res_rms_E_ms"], 8.12, 0.15),
        ("连续谐波 f_L (Hz)", current["f_L"], 0.78316, 0.0002),
        ("连续谐波 f_E (Hz)", current["euler"]["f_E"], 0.78941, 0.0002),
        ("连续谐波漂移速度 (mm/s)", current["euler"]["U_drift"], 15.81, 0.15),
    ])
    summary = (
        f"936段/375148点 | 12-09 c_E={cs['c_E']:.2f} mm/s | f_E={eul['f_E']:.4f} Hz | "
        f"残差={cs['res_rms_E_ms']:.1f} ms | 连续谐波 c_E={current['c_E']:.2f} mm/s"
    )
    return summary, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--staged", action="store_true", help="Git pre-commit 模式（聚焦暂存区变更）")
    parser.add_argument("--verify-hashes", action="store_true", help="逐字节核验全部定稿快照 SHA-256")
    parser.add_argument("--golden", action="store_true", help="附加运行全量快照哈希与论文金标准物理指标契约核对")
    parser.add_argument("--skip-tests", action="store_true", help="跳过回归单元测试")
    args = parser.parse_args()

    t0 = time.perf_counter()
    all_errors: list[str] = []

    # 1. Git 卫生检查
    git_errs = check_git_hygiene(staged_only=args.staged)
    if git_errs:
        all_errors.extend(git_errs)
        print("[1/4] ✗ Git 卫生检查未通过")
    else:
        print("[1/4] ✓ Git 暂存与工作区卫生正常")

    # 2. 静态语法与致命错误检查
    static_mode, static_errs = check_static_errors(staged_only=args.staged)
    if static_errs:
        all_errors.extend(static_errs)
        print(f"[2/4] ✗ 静态错误检查未通过 ({static_mode})")
    else:
        print(f"[2/4] ✓ 静态致命错误扫描通过 ({static_mode})")

    # 3. 定稿数据快照完整性检查
    full_hash = args.verify_hashes or args.golden
    n_snap, snap_errs = verify_snapshots(check_hashes=full_hash)
    snap_mode = "全量 SHA-256 + 只读锁" if full_hash else "大小 + 只读锁"
    if snap_errs:
        all_errors.extend(snap_errs)
        print(f"[3/4] ✗ 定稿快照保护异常 ({snap_mode})")
    else:
        print(f"[3/4] ✓ 定稿快照完好且处于只读保护 ({n_snap} 个文件, {snap_mode})")

    # 4. 回归单元测试
    if args.skip_tests:
        print("[4/4] - 已跳过回归单元测试")
    else:
        t_test = time.perf_counter()
        n_tests, test_errs = run_regression_tests()
        dt_test = time.perf_counter() - t_test
        if test_errs:
            all_errors.extend(test_errs)
            print(f"[4/4] ✗ 回归单元测试失败 ({dt_test:.1f}s)")
        else:
            print(f"[4/4] ✓ 回归单元测试全部通过 (4 组共 {n_tests} 项, {dt_test:.1f}s)")

    # 5. 可选论文金标准物理指标契约
    if args.golden:
        t_gold = time.perf_counter()
        gold_summary, gold_errs = check_golden_metrics()
        dt_gold = time.perf_counter() - t_gold
        if gold_errs:
            all_errors.extend(gold_errs)
            print(f"[附加] ✗ 论文金标准物理指标契约漂移 ({dt_gold:.1f}s)")
        else:
            print(f"[附加] ✓ 论文金标准物理指标零漂移 ({gold_summary}, {dt_gold:.1f}s)")

    elapsed = time.perf_counter() - t0
    if all_errors:
        print(f"\n[阻断] 防错门禁发现 {len(all_errors)} 项问题（耗时 {elapsed:.1f}s）：", file=sys.stderr)
        for err in all_errors:
            print(f"  • {err}", file=sys.stderr)
        return 1

    print(f"\n[放行] 全部防错检查通过（总耗时 {elapsed:.1f}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
