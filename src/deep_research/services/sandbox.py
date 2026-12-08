"""OS kernel-level Docker Warm Pool Sandbox with AST defense-in-depth pre-check.

Security architecture (Defense-in-Depth):
1. Fast-fail AST pre-check catches obvious dangerous imports/builtins before touching Docker.
2. True security boundary is enforced by the Linux kernel inside hardened containers:
   - Namespaces: PID, Mount, Network (--network=none)
   - cgroups: memory, swap, CPU, and PIDs hard caps (--pids-limit=64)
   - Least privilege: non-root uid 1000, --cap-drop=ALL, --security-opt=no-new-privileges:true
   - Immutable rootfs: --read-only with noexec/nosuid tmpfs workspace
   - Burn-after-use Warm Pool: pre-warmed idle containers execute via `docker exec` for low
     latency, then are asynchronously destroyed and replaced to prevent cross-task state leaks.
"""

from __future__ import annotations

import ast
import atexit
import io
import logging
import queue
import subprocess
import tarfile
import threading
import time
import uuid
from pathlib import Path

from deep_research.core.observability import record_tool_call
from deep_research.services.interfaces import CodeExecutionResult

logger = logging.getLogger(__name__)

BLOCKED_MODULES = frozenset(
    {
        "subprocess",
        "shutil",
        "socket",
        "http",
        "urllib",
        "requests",
        "httpx",
        "ctypes",
        "multiprocessing",
        "pty",
        "fcntl",
        "resource",
        "signal",
        "webbrowser",
    }
)

BLOCKED_BUILTINS = frozenset({"eval", "exec", "compile", "__import__", "breakpoint"})

BLOCKED_OS_ATTRS = frozenset(
    {
        "system",
        "popen",
        "fork",
        "kill",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "chmod",
        "chown",
        "execl",
        "execle",
        "execlp",
        "execv",
        "execve",
        "execvp",
        "spawnl",
        "spawnv",
    }
)

CHART_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".svg"})

# Injected before user code inside the Linux container to ensure headless rendering & Chinese fonts.
_MATPLOTLIB_PREAMBLE = """\
import os as _sb_os
try:
    import matplotlib as _sb_mpl
    _sb_mpl.use("Agg")
    import matplotlib.pyplot as _sb_plt
    _sb_plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]
    _sb_plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass
"""


def validate_code_ast(code: str) -> str | None:
    """Fast-fail static AST check (application-layer pre-filter, NOT the primary security boundary).

    Returns an error description if blocked or syntactically invalid, else None.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in BLOCKED_MODULES:
                    return f"SecurityError: 禁止导入受限模块 '{root_mod}'。"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in BLOCKED_MODULES:
                return f"SecurityError: 禁止从受限模块 '{root_mod}' 导入。"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_BUILTINS:
                return f"SecurityError: 禁止调用高危内置函数 '{node.func.id}()'。"
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "os"
                and node.func.attr in BLOCKED_OS_ATTRS
            ):
                return f"SecurityError: 禁止调用受限系统接口 'os.{node.func.attr}()'。"
    return None


def truncate_output(text: str, max_chars: int = 4000) -> str:
    """Keep head + tail of stdout/stderr so huge DataFrame prints cannot blow up LLM context."""
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    omitted = len(text) - max_chars
    return f"{text[:head]}\n... [已截断 {omitted} 字符以保护上下文窗口] ...\n{text[-tail:]}"


def _build_tar_bytes(files: list[tuple[str, bytes, int]]) -> bytes:
    """Build an in-memory POSIX tar archive for cross-platform `docker cp` streaming."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for arcname, payload, mode in files:
            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            info.mode = mode
            info.uid = 1000
            info.gid = 1000
            tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def _collect_input_file_entries(
    input_files: list[str] | dict[str, str] | None,
) -> list[tuple[str, bytes, int]]:
    """Build read-only tar entries for `/workspace/data/`, honoring explicit filename aliases."""
    entries: list[tuple[str, bytes, int]] = []
    if not input_files:
        return entries

    items = (
        input_files.items()
        if isinstance(input_files, dict)
        else ((Path(raw_path).name, raw_path) for raw_path in input_files)
    )
    seen_names: set[str] = set()
    for target_name, raw_path in items:
        p = Path(raw_path)
        if not p.is_file():
            continue
        safe_name = Path(str(target_name)).name
        if not safe_name or safe_name in {".", ".."}:
            safe_name = p.name
        if safe_name in seen_names:
            continue
        seen_names.add(safe_name)
        entries.append((safe_name, p.read_bytes(), 0o444))
    return entries


class DockerWarmPoolSandbox:
    """Hardened Linux-kernel Docker sandbox with a burn-after-use Warm Container Pool."""

    def __init__(
        self,
        image: str = "deep-research-sandbox:latest",
        pool_size: int = 2,
        timeout_seconds: int = 30,
        memory_limit: str = "512m",
        cpu_limit: str = "1.0",
        pids_limit: int = 64,
        max_output_chars: int = 4000,
        chart_output_root: str | Path = "outputs/charts",
        enable_ast_precheck: bool = True,
        auto_warm: bool = False,
    ) -> None:
        self.image = image
        self.pool_size = max(0, pool_size)
        self.timeout_seconds = timeout_seconds
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.pids_limit = pids_limit
        self.max_output_chars = max_output_chars
        self.chart_output_root = Path(chart_output_root)
        self.enable_ast_precheck = enable_ast_precheck

        self._pool: queue.Queue[str] = queue.Queue()
        self._active_containers: set[str] = set()
        self._lock = threading.Lock()
        self._closed = False

        atexit.register(self.close)
        if auto_warm and self.pool_size > 0:
            self.warm_up()

    def _spawn_container(self) -> str:
        cmd = [
            "docker",
            "run",
            "-d",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true",
            "--user",
            "1000:1000",
            "--memory",
            self.memory_limit,
            "--memory-swap",
            self.memory_limit,
            "--cpus",
            self.cpu_limit,
            "--pids-limit",
            str(self.pids_limit),
            "--tmpfs",
            "/workspace:rw,noexec,nosuid,size=128m,uid=1000,gid=1000",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m,uid=1000,gid=1000",
            "--label",
            "app=deep-research-sandbox",
            self.image,
            "sh",
            "-c",
            "mkdir -p /workspace/data /workspace/charts /tmp/matplotlib && exec sleep infinity",
        ]
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"无法启动 Docker 沙箱容器 (image={self.image}): {proc.stderr.strip()}"
            )
        cid = proc.stdout.strip()
        with self._lock:
            self._active_containers.add(cid)
        return cid

    def _destroy_container(self, cid: str) -> None:
        try:
            subprocess.run(
                ["docker", "rm", "-f", cid],
                check=False,
                capture_output=True,
                timeout=15,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to remove sandbox container %s: %s", cid[:12], exc)
        finally:
            with self._lock:
                self._active_containers.discard(cid)

    def _refill_one_sync(self) -> None:
        if self._closed or self.pool_size <= 0:
            return
        try:
            cid = self._spawn_container()
            if self._closed:
                self._destroy_container(cid)
            else:
                self._pool.put(cid)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to pre-warm sandbox container: %s", exc)

    def warm_up(self, blocking: bool = False) -> None:
        """Pre-warm `pool_size` hardened idle containers so execution skips cold-start latency."""
        needed = max(0, self.pool_size - self._pool.qsize())
        if needed == 0:
            return
        threads = [
            threading.Thread(target=self._refill_one_sync, daemon=True) for _ in range(needed)
        ]
        for t in threads:
            t.start()
        if blocking:
            for t in threads:
                t.join(timeout=30)

    def _acquire_container(self) -> tuple[str, bool]:
        try:
            cid = self._pool.get_nowait()
            return cid, True
        except queue.Empty:
            cid = self._spawn_container()
            return cid, False

    def _retire_and_refill_async(self, cid: str) -> None:
        """Burn-after-use: destroy used container asynchronously and replenish the warm pool."""

        def _worker() -> None:
            self._destroy_container(cid)
            if not self._closed and self._pool.qsize() < self.pool_size:
                self._refill_one_sync()

        threading.Thread(target=_worker, daemon=True).start()

    def _stream_tar_into_container(
        self, cid: str, dest_dir: str, entries: list[tuple[str, bytes, int]]
    ) -> None:
        if not entries:
            return
        tar_bytes = _build_tar_bytes(entries)
        proc = subprocess.run(
            ["docker", "exec", "-i", cid, "tar", "-xf", "-", "-C", dest_dir],
            check=False,
            input=tar_bytes,
            capture_output=True,
            timeout=15,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"向沙箱注入文件失败 ({dest_dir}): {err}")

    def _extract_charts(self, cid: str, run_id: str) -> list[str]:
        proc = subprocess.run(
            ["docker", "exec", cid, "tar", "-cf", "-", "-C", "/workspace/charts", "."],
            check=False,
            capture_output=True,
            timeout=15,
        )
        if proc.returncode != 0 or not proc.stdout:
            return []

        saved_paths: list[str] = []
        target_dir = self.chart_output_root / run_id
        with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:*") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if Path(name).suffix.lower() not in CHART_EXTENSIONS:
                    continue
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                target_dir.mkdir(parents=True, exist_ok=True)
                dest = target_dir / name
                dest.write_bytes(extracted.read())
                saved_paths.append(dest.as_posix())
        return sorted(saved_paths)

    def execute(
        self,
        code: str,
        input_files: list[str] | dict[str, str] | None = None,
        workdir: str | None = None,
    ) -> CodeExecutionResult:
        """Run Python code inside an isolated, read-only, network-disabled Docker container."""
        t0 = time.perf_counter()

        if self.enable_ast_precheck:
            ast_err = validate_code_ast(code)
            if ast_err is not None:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                record_tool_call("sandbox.execute", duration_ms=elapsed_ms, error=True)
                return CodeExecutionResult(
                    success=False,
                    stdout="",
                    stderr=ast_err,
                    generated_charts=[],
                    execution_ms=elapsed_ms,
                    used_warm_container=False,
                )

        cid: str | None = None
        used_warm = False
        run_id = uuid.uuid4().hex[:10]

        try:
            cid, used_warm = self._acquire_container()

            # 1. Inject input data files as read-only (0o444) into /workspace/data/
            data_entries = _collect_input_file_entries(input_files)
            self._stream_tar_into_container(cid, "/workspace/data", data_entries)

            # 2. Inject wrapped Python script as read-only (0o444) into /workspace/run_task.py
            wrapped_script = f"{_MATPLOTLIB_PREAMBLE}\n{code}\n"
            self._stream_tar_into_container(
                cid,
                "/workspace",
                [("run_task.py", wrapped_script.encode("utf-8"), 0o444)],
            )

            # 3. Execute inside container with hard wall-clock timeout
            exec_proc = subprocess.run(
                [
                    "docker",
                    "exec",
                    "-e",
                    "DATA_DIR=/workspace/data",
                    "-e",
                    "CHART_OUTPUT_DIR=/workspace/charts",
                    cid,
                    "python",
                    "/workspace/run_task.py",
                ],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
            )

            stdout = truncate_output(exec_proc.stdout.strip(), self.max_output_chars)
            stderr = truncate_output(exec_proc.stderr.strip(), self.max_output_chars)
            charts = self._extract_charts(cid, run_id) if exec_proc.returncode == 0 else []

            elapsed_ms = (time.perf_counter() - t0) * 1000
            ok = exec_proc.returncode == 0
            record_tool_call("sandbox.execute", duration_ms=elapsed_ms, error=not ok)
            return CodeExecutionResult(
                success=ok,
                stdout=stdout,
                stderr=stderr,
                generated_charts=charts,
                execution_ms=elapsed_ms,
                used_warm_container=used_warm,
            )
        except subprocess.TimeoutExpired:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            record_tool_call("sandbox.execute", duration_ms=elapsed_ms, error=True)
            return CodeExecutionResult(
                success=False,
                stdout="",
                stderr=(
                    f"TimeoutError: 代码执行超过 {self.timeout_seconds} 秒上限，"
                    "沙箱容器已被强制终止。"
                ),
                generated_charts=[],
                execution_ms=(time.perf_counter() - t0) * 1000,
                used_warm_container=used_warm,
            )
        finally:
            if cid is not None:
                self._retire_and_refill_async(cid)

    def close(self) -> None:
        """Destroy all idle and active containers owned by this sandbox instance."""
        if self._closed:
            return
        self._closed = True
        while True:
            try:
                cid = self._pool.get_nowait()
                self._destroy_container(cid)
            except queue.Empty:
                break
        with self._lock:
            remaining = list(self._active_containers)
        for cid in remaining:
            self._destroy_container(cid)
