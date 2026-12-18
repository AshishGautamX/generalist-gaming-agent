"""Offline SGLang (Pennyroyal v2.5.3) server preparation and process lifecycle.

Exact modular extraction of Cell 8 from gga-sglang-cache-builder.ipynb (v21).
Nothing touches the GPU or spawns subprocesses at import time.
"""
from __future__ import annotations

import contextlib
import copy
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from src import config


def run(cmd: list[Any], *, check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    cmd_str = list(map(str, cmd))
    print("$", shlex.join(cmd_str))
    result = subprocess.run(cmd_str, text=True, capture_output=True, env=env)
    if result.stdout.strip():
        print(result.stdout.strip()[-6000:])
    if result.stderr.strip() and result.returncode:
        print(result.stderr.strip()[-6000:])
    if check and result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {shlex.join(cmd_str)}")
    return result


def find_unique(root: Path | str, name: str, *, directory: bool = False, required: bool = True) -> Path | None:
    root_p = Path(root)
    direct = root_p if root_p.name == name else root_p / name
    valid = (lambda p: p.is_dir()) if directory else (lambda p: p.is_file())
    if valid(direct):
        return direct
    hits = sorted(p for p in root_p.rglob(name) if valid(p))
    if len(hits) > 1:
        raise RuntimeError(f"Multiple {name} matches under {root_p}; use a more specific directory: {hits}")
    if hits:
        return hits[0]
    if required:
        raise FileNotFoundError(f"{name} not found under {root_p}")
    return None


def sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def indexed_shards(root: Path | str) -> tuple[dict[str, Any], list[str]]:
    root_p = Path(root)
    index = json.loads((root_p / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values()))
    if not names:
        raise RuntimeError(f"Empty weight index: {root_p}")
    for name in names:
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise RuntimeError(f"Invalid shard path: {name}")
        p = root_p / rel
        if not p.is_file() or p.stat().st_size < 8:
            raise RuntimeError(f"Missing/empty shard: {p}")
    return index, names


def prepare_draft_view(target: Path | str, source_root: Path | str, work_root: Path | str) -> Path:
    """Adapt metadata only; link original dataset weights without copying them."""
    target_p, source_root_p, work_root_p = map(Path, (target, source_root, work_root))
    configs = [source_root_p / "config.json"] if (source_root_p / "config.json").is_file() else []
    configs += sorted(p for p in source_root_p.rglob("config.json") if p not in configs)
    candidates = []
    for path in configs:
        cfg = json.loads(path.read_text())
        q = cfg.get("quantization_config", {})
        if q.get("quant_method") == "compressed-tensors" and "mtp_routed_experts" in q.get("config_groups", {}):
            candidates.append((path.parent, cfg))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one INT4 g32 MTP checkpoint under DRAFT_MODEL_DIR={source_root_p}; found {len(candidates)}"
        )
    source, cfg = candidates[0]
    index, shards = indexed_shards(source)
    if not any(k.startswith("mtp.layers.0.mlp.experts.") for k in index["weight_map"]):
        raise RuntimeError("Draft index does not contain the expected MTP experts")
    cfg = copy.deepcopy(cfg)
    q = cfg["quantization_config"]
    group = q["config_groups"]["mtp_routed_experts"]
    w = group["weights"]
    if (w["num_bits"], w["group_size"], w["symmetric"]) != (4, 32, True):
        raise RuntimeError("Expected symmetric INT4 group32 draft experts")
    if group["targets"] not in (["RoutedExperts"], [config.EXPERT_TARGET]):
        raise RuntimeError(f"Unexpected draft target rules: {group['targets']}")
    if q.get("ignore", []) not in ([], [config.DENSE_IGNORE]):
        raise RuntimeError("Unexpected draft ignore rules")
    group["targets"] = [config.EXPERT_TARGET]
    q["ignore"] = [config.DENSE_IGNORE]
    identity = json.dumps(
        {"source": str(source.resolve()), "target": str(target_p.resolve()), "config": cfg}, sort_keys=True
    )
    suffix = hashlib.sha256(identity.encode()).hexdigest()[:16]
    view = work_root_p / f"draft-view-{suffix}"
    view.mkdir(parents=True, exist_ok=True)
    config_path = view / "config.json"
    config_text = json.dumps(cfg, indent=2) + "\n"
    if config_path.exists() or config_path.is_symlink():
        if config_path.is_symlink() or config_path.read_text() != config_text:
            raise RuntimeError(f"Unexpected existing draft-view config: {config_path}")
    else:
        config_path.write_text(config_text)
    links = {name: source / name for name in shards}
    links["model.safetensors.index.json"] = source / "model.safetensors.index.json"
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "generation_config.json",
    ):
        if (target_p / name).is_file():
            links[name] = target_p / name
    for name, src in links.items():
        dest = view / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            if not dest.is_symlink() or dest.resolve() != src.resolve():
                raise RuntimeError(f"Unexpected existing draft-view file: {dest}")
        else:
            dest.symlink_to(src.resolve())
    print(f"Draft source: {source}\nSGLang draft view: {view} ({len(shards)} linked weight shards)")
    return view


def precache(*paths: str, times: int = 1, delay: float = 0, threads: int = 16) -> None:
    if delay:
        time.sleep(delay)
    print("Precaching: Started...")
    start_time = time.time()
    chunk_size = 32 * 1024 * 1024
    chunks: list[tuple[int, str, int, int]] = []
    total_size = 0
    file_count = 0

    def _add_file(i: int, path: str) -> None:
        nonlocal total_size, file_count
        size = os.path.getsize(path)
        total_size += size
        file_count += 1
        for offset in range(0, max(size, 1), chunk_size):
            length = min(chunk_size, size - offset)
            chunks.append((i, path, offset, length))

    for i, path in enumerate(paths):
        try:
            if os.path.isfile(path):
                _add_file(i, path)
                continue
            for root, _, files in os.walk(path):
                for file_name in files:
                    file_path = os.path.join(root, file_name)
                    if os.path.isfile(file_path):
                        _add_file(i, file_path)
        except Exception:
            pass

    chunks.sort()
    local = threading.local()

    def _read_chunk(chunk: tuple[int, str, int, int]) -> None:
        try:
            buf = local.buf
        except AttributeError:
            local.buf = buf = bytearray(chunk_size)
        _, path, offset, _ = chunk
        try:
            with open(path, "rb") as f:
                f.seek(offset)
                remaining = chunk_size
                for _ in range(1024):
                    n = f.readinto(buf)
                    if not n:
                        break
                    remaining -= n
                    if remaining <= 0:
                        break
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for _ in range(times):
            list(pool.map(_read_chunk, chunks))

    elapsed = time.time() - start_time
    print(f"Precaching: loaded {file_count} files ({total_size / 1e9:.2f} GB) in {elapsed:.2f} seconds.\n")


def _py_version(exe: str | None) -> tuple[int, int, bool] | None:
    try:
        out = subprocess.run(
            [
                str(exe),
                "-c",
                "import sys, sysconfig, os; print(sys.version_info[0], sys.version_info[1], "
                "int(os.path.isfile(os.path.join(sysconfig.get_paths()['include'], 'Python.h'))))",
            ],
            text=True,
            capture_output=True,
            timeout=30,
        ).stdout.split()
        return int(out[0]), int(out[1]), bool(int(out[2]))
    except Exception:
        return None


def _usable312(exe: str | None) -> bool:
    v = _py_version(exe) if exe and os.path.isfile(exe) else None
    return v is not None and v[:2] == (3, 12) and v[2]


def find_python312(input_root: Path | str = "/kaggle/input") -> str:
    """Locate a CPython 3.12 with headers (system or python-build-standalone under Kaggle input)."""
    cands = [
        shutil.which("python3.12"),
        "/usr/bin/python3.12",
        "/usr/local/bin/python3.12",
        "/opt/conda/bin/python3.12",
        *sorted(glob.glob("/opt/conda/envs/*/bin/python3.12")),
        *sorted(glob.glob("/root/.local/share/uv/python/cpython-3.12*/bin/python3.12")),
        "/tmp/py312/python/bin/python3.12",
    ]
    for exe in cands:
        if _usable312(exe):
            return str(exe)
    dest = Path("/tmp/py312")
    root = Path(input_root)
    tars = sorted(p for p in root.rglob("cpython-3.12*x86_64*linux-gnu*.tar.gz")) if root.is_dir() else []
    dirs = (
        sorted(
            p.parents[1]
            for p in root.rglob("python3.12")
            if p.parent.name == "bin" and (p.parents[1] / "include").is_dir()
        )
        if root.is_dir()
        else []
    )
    if tars:
        import tarfile

        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        with tarfile.open(tars[0]) as tf:
            tf.extractall(dest, filter="tar") if sys.version_info >= (3, 12) else tf.extractall(dest)
    elif dirs:
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(dirs[0], dest / "python", symlinks=True)
    else:
        raise RuntimeError(
            "No Python 3.12 found. The Pennyroyal wheelhouse only has cp312 wheels. Attach a dataset with "
            "python-build-standalone 'cpython-3.12.<x>+<date>-x86_64-unknown-linux-gnu-install_only.tar.gz', "
            "or pin the notebook to a Python 3.12 Kaggle image."
        )
    exe_p = dest / "python/bin/python3.12"
    for p in (dest / "python/bin").iterdir():
        with contextlib.suppress(Exception):
            p.chmod(0o755)
    if not _usable312(str(exe_p)):
        raise RuntimeError(f"Attached Python 3.12 at {exe_p} does not run or lacks headers")
    return str(exe_p)


def flash_healthy(url: str | None = None, timeout: float = 2.0) -> bool:
    base = (url or config.FLASH_URL).rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


class SGLangServer:
    """Manages offline Pennyroyal SGLang installation, SM120 cache restoration, and background process."""

    def __init__(
        self,
        *,
        prefix: str = config.SGLANG_PREFIX,
        log_path: str | Path | None = None,
        port: int = config.SERVED_MODEL_PORT,
        url: str | None = None,
        cfg: dict[str, Any] | None = None,
        notebook_start_time: float | None = None,
        input_root: str | Path = "/kaggle/input",
    ) -> None:
        self.prefix = prefix
        self.venv = f"{prefix}/venv"
        self.python = f"{self.venv}/bin/python"
        self.sglang = f"{self.venv}/bin/sglang"
        self.log = str(log_path or (config.WORKING_DIR / "serve.log"))
        self.port = int(port)
        self.url = (url or f"http://127.0.0.1:{self.port}").rstrip("/")
        self.cfg = dict(cfg) if cfg is not None else config.default_sglang_cfg()
        self.start_time = float(notebook_start_time or config.NOTEBOOK_START_TIME)
        self.input_root = Path(input_root)
        self.proc: subprocess.Popen | None = None
        self.args: list[str] | None = None
        self.env: dict[str, str] | None = None

    def healthy(self, timeout: float = 2.0) -> bool:
        return flash_healthy(self.url, timeout=timeout)

    def show_log_tail(self, n: int = 6000) -> None:
        with contextlib.suppress(Exception):
            with open(self.log, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - n))
                print(f.read().decode(errors="replace"))

    def prepare(self, model_dir: Path | str, draft_model_dir: Path | str | None, wheelhouse_dir: Path | str) -> tuple[list[str], dict[str, str]]:
        py312 = find_python312(self.input_root)
        print("server interpreter:", py312, _py_version(py312))
        model_dir_str = str(Path(model_dir).expanduser().resolve())
        assert Path(model_dir_str).is_dir(), f"model dir not found: {model_dir_str}"
        cfg = self.cfg
        assert cfg["CUDAGRAPH_MAXBS"] >= cfg["MAXREQ"], "CUDAGRAPH_MAXBS must cover MAXREQ"
        assert cfg["CHUNK"] > 0 and cfg["CHUNK"] % 64 == 0
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", self.port)) == 0:
                raise RuntimeError(f"Port {self.port} is occupied; stop the existing server before rerunning")

        Path(self.prefix).mkdir(parents=True, exist_ok=True)
        Path(self.log).parent.mkdir(parents=True, exist_ok=True)
        wheels = find_unique(wheelhouse_dir, "wheels", directory=True)
        lock = find_unique(wheelhouse_dir, "requirements.lock")
        assert wheels is not None and lock is not None
        sglang_wheels = sorted(wheels.glob("sglang-*.whl"))
        assert len(sglang_wheels) == 1, f"Expected one SGLang wheel, found {sglang_wheels}"
        wheel = sglang_wheels[0]
        install_marker = Path(self.prefix) / "installed-bundle.txt"

        install_env = dict(os.environ, UV_OFFLINE="1", UV_PYTHON_DOWNLOADS="never", PYTHONNOUSERSITE="1")
        install_env.pop("PYTHONPATH", None)
        prebuilt = (
            next((p for p in self.input_root.rglob("sgl-intel-prebuilt.tar*") if p.is_file()), None)
            if self.input_root.is_dir()
            else None
        )
        if prebuilt is not None and not Path(self.sglang).exists():
            t_ext = time.time()
            print(f"=== extracting prebuilt SGLang + SM120 cache from {prebuilt} ===")
            if prebuilt.name.endswith(".zst"):
                subprocess.run(f"tar -I zstd -xf {prebuilt} -C {self.prefix}", shell=True, check=True)
            else:
                subprocess.run(f"tar -xf {prebuilt} -C {self.prefix}", shell=True, check=True)
            for lc in Path(self.venv).rglob("libcuda.so"):
                lc.unlink(missing_ok=True)
            install_marker.write_text("install")
            print(f"=== extracted in {time.time() - t_ext:.1f}s ===")

        if (
            not Path(self.sglang).exists()
            or not install_marker.is_file()
            or (_py_version(self.python) or (0, 0))[:2] != (3, 12)
        ):
            print("=== installing Pennyroyal (offline) ===")
            uv_wheels = sorted(wheels.glob("uv-*.whl"))
            assert len(uv_wheels) == 1, "Expected one bundled uv wheel"
            uv_binary = Path(self.prefix) / "bin/uv"
            uv_binary.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(uv_wheels[0]) as archive:
                members = [n for n in archive.namelist() if Path(n).name == "uv" and not n.endswith("/")]
                assert len(members) == 1, "Cannot identify the Linux uv executable in its wheel"
                binary = archive.read(members[0])
                assert binary.startswith(b"\x7fELF"), "Bundled uv executable is not a Linux ELF binary"
                uv_binary.write_bytes(binary)
            uv_binary.chmod(0o755)
            uv = [str(uv_binary)]
            if Path(self.python).exists() and (_py_version(self.python) or (0, 0))[:2] != (3, 12):
                shutil.rmtree(self.venv, ignore_errors=True)
            if not Path(self.python).exists():
                run(uv + ["venv", "--python", py312, self.venv], env=install_env)
            install = uv + ["pip", "install", "--python", self.python, "--no-index", "--find-links", str(wheels)]
            run(install + ["-r", str(lock)], env=install_env)
            run(install + ["--reinstall", "--no-deps", str(wheel)], env=install_env)
            install_marker.write_text("install")
        else:
            print(f"Matching offline bundle already installed at {self.venv}")

        cu13 = sorted(Path(self.venv).glob("lib/python*/site-packages/nvidia/cu13"))
        if not cu13 or not (cu13[0] / "bin/nvcc").is_file():
            raise RuntimeError("Bundled CUDA 13 nvcc missing; check that the complete Pennyroyal wheelhouse was uploaded")
        cuda_home = str(cu13[0])
        libdir = Path(cuda_home) / "lib"
        lib64 = Path(cuda_home) / "lib64"
        if not lib64.exists() and not lib64.is_symlink():
            lib64.symlink_to("lib")
        for so in sorted(libdir.glob("*.so.*")):
            link = libdir / re.sub(r"\.so\..*$", ".so", so.name)
            if not link.exists() and not link.is_symlink():
                link.symlink_to(so.name)
        assert (libdir / "libcudart.so").exists(), "libcudart.so missing: JIT linker cannot find CUDA runtime"
        if not (libdir / "libcuda.so").exists():
            candidates = []
            for directory in ("/usr/local/nvidia/lib64", "/usr/local/nvidia/lib", "/usr/lib/x86_64-linux-gnu", "/usr/lib64"):
                candidates += sorted(p for p in Path(directory).glob("libcuda.so*") if p.is_file())
            if not candidates:
                code = 'import torch; torch.cuda.init(); print(open("/proc/self/maps").read())'
                maps = run([self.python, "-c", code], env=install_env).stdout
                candidates = [Path(p) for p in re.findall(r"(/[^\s]*libcuda\.so[^\s]*)", maps)]
            if not candidates:
                raise RuntimeError("GPU driver libcuda.so not found")
            link = libdir / "libcuda.so"
            if link.is_symlink():
                link.unlink()
            link.symlink_to(candidates[0].resolve())
        cxx = next((c for c in ("g++-15", "g++-14", "g++-13", "g++-12", "g++-11", "g++") if shutil.which(c)), None)
        assert cxx, "Host C++ compiler not found"
        cc = cxx.replace("g++", "gcc")
        assert shutil.which(cc), f"Matching C compiler missing: {cc}"

        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        cache = f"{self.prefix}/cache"
        jit_tar = (
            next((p for p in self.input_root.rglob("sgl-intel-cache.tar*") if p.is_file()), None)
            if self.input_root.is_dir()
            else None
        )
        if jit_tar is not None and not Path(cache, "dot_tilelang").is_dir():
            t_j = time.time()
            subprocess.run(f"tar -xf {jit_tar} -C {self.prefix}", shell=True, check=True)
            print(f"=== restored JIT cache from {jit_tar} in {time.time() - t_j:.1f}s ===")
        elif self.input_root.is_dir():
            jit_dir = next((p.parent for p in self.input_root.rglob("dot_tilelang") if p.is_dir()), None)
            if jit_dir is not None and not Path(cache, "dot_tilelang").is_dir():
                t_j = time.time()
                files = [p for p in jit_dir.rglob("*") if p.is_file()]
                for p in jit_dir.rglob("*"):
                    if p.is_dir():
                        Path(cache, p.relative_to(jit_dir)).mkdir(parents=True, exist_ok=True)

                def _cp(src: Path) -> None:
                    dst = Path(cache, src.relative_to(jit_dir))
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)

                with ThreadPoolExecutor(max_workers=8) as ex:
                    list(ex.map(_cp, files))
                print(f"=== copied unpacked JIT cache ({len(files)} files) from {jit_dir} in {time.time() - t_j:.1f}s ===")

        if Path(cache, "dot_tilelang").is_dir() and not Path("/root/.tilelang").exists():
            shutil.copytree(Path(cache, "dot_tilelang"), Path("/root/.tilelang"), dirs_exist_ok=True)
        subprocess.run(f"chmod -R u+rwX {cache} /root/.tilelang 2>/dev/null || true", shell=True)
        for name in ("huggingface", "torch", "torchinductor", "triton", "flashinfer", "cuda", "sglang/jit"):
            Path(cache, name).mkdir(parents=True, exist_ok=True)
        env.update(
            {
                "PYTHONNOUSERSITE": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "UV_OFFLINE": "1",
                "UV_PYTHON_DOWNLOADS": "never",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "CUDA_HOME": cuda_home,
                "CUDACXX": f"{cuda_home}/bin/nvcc",
                "PATH": f"{cuda_home}/bin:{self.venv}/bin:" + env.get("PATH", ""),
                "LD_LIBRARY_PATH": f"{cuda_home}/lib64:{cuda_home}/lib:" + env.get("LD_LIBRARY_PATH", ""),
                "CC": cc,
                "CXX": cxx,
                "CUDAHOSTCXX": cxx,
                "TORCH_CUDA_ARCH_LIST": "12.0",
                "HF_HOME": f"{cache}/huggingface",
                "XDG_CACHE_HOME": cache,
                "TORCH_HOME": f"{cache}/torch",
                "CUDA_CACHE_PATH": f"{cache}/cuda",
                "TORCHINDUCTOR_CACHE_DIR": f"{cache}/torchinductor",
                "TRITON_CACHE_DIR": f"{cache}/triton",
                "FLASHINFER_WORKSPACE_BASE": f"{cache}/flashinfer",
                "SGLANG_CACHE_DIR": f"{cache}/sglang",
                "SGLANG_JIT_CACHE_DIR": f"{cache}/sglang/jit",
                "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
                "OMP_NUM_THREADS": "8",
                "MKL_NUM_THREADS": "8",
                "TOKENIZERS_PARALLELISM": "false",
                "MAX_JOBS": "8",
                "CMAKE_BUILD_PARALLEL_LEVEL": "8",
                "FLASHINFER_NINJA_JOBS": "8",
                "FLASHINFER_NVCC_THREADS": "2",
                "TORCHINDUCTOR_COMPILE_THREADS": "8",
                "SGLANG_ENABLE_SM120_LOWM_BF16_GEMM": "1",
                "SGLANG_SM120_ONLINE_MXFP8": "0",
                "SGLANG_SM120_LOWM_FP8_WEIGHT": "0",
                "SGLANG_SM120_LM_HEAD_FP8": "0",
                "SGLANG_MAMBA_CONV_DTYPE": "bfloat16",
                "SGLANG_NUMA_BIND_V2": "false",
                "SGLANG_MM_PREPROCESS_DEVICE": "cpu",
                "NUMPY_MADVISE_HUGEPAGE": "0",
            }
        )
        run([str(Path(cuda_home) / "bin/nvcc"), "--version"], env=env)
        print("Host compiler:", cxx)
        run(
            [
                self.python,
                "-c",
                "import sglang, torch; "
                "print('sglang', sglang.__version__, '| torch', torch.__version__); "
                "assert torch.cuda.is_available(), 'CUDA unavailable'; "
                "print('GPU:', torch.cuda.get_device_name(0), 'capability:', torch.cuda.get_device_capability(0))",
            ],
            env=env,
        )

        target_cfg = json.loads(Path(model_dir_str, "config.json").read_text())
        q = target_cfg.get("quantization_config", {})
        assert q.get("quant_method") == "auto-round" and q.get("bits") == 4, (
            "MODEL_DIR must be the Intel/albucino AutoRound INT4 checkpoint"
        )
        _, target_shards = indexed_shards(model_dir_str)
        print(
            "Target:",
            model_dir_str,
            "| shards:",
            len(target_shards),
            "| PLE dtype:",
            target_cfg.get("text_config", {}).get("ple_embedding_dtype", "checkpoint default (typically BF16)"),
        )
        draft_view = None
        if cfg["SPEC"]:
            assert draft_model_dir and Path(draft_model_dir).is_dir(), f"draft dir not found: {draft_model_dir}"
            draft_view = prepare_draft_view(model_dir_str, draft_model_dir, self.prefix)

        graph_bs = sorted({1, 2, 4, 7, 8, 9, 10, cfg["MAXREQ"], cfg["CUDAGRAPH_MAXBS"]})
        graph_bs = [n for n in graph_bs if n <= cfg["CUDAGRAPH_MAXBS"]]
        args = [
            self.sglang,
            "serve",
            "--model-path",
            model_dir_str,
            "--load-format",
            "safetensors",
            "--model-loader-extra-config",
            '{"enable_multithread_load":false}',
            "--served-model-name",
            str(cfg["SERVED_NAME"]),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--tensor-parallel-size",
            "1",
            "--dtype",
            "bfloat16",
            "--quantization",
            "auto-round",
            "--kv-cache-dtype",
            cfg["KVDTYPE"],
            "--mem-fraction-static",
            str(cfg["MEMFRAC"]),
            "--context-length",
            str(cfg["CTX"]),
            "--page-size",
            "64",
            "--max-running-requests",
            str(cfg["MAXREQ"]),
            "--chunked-prefill-size",
            str(cfg["CHUNK"]),
            "--max-prefill-tokens",
            str(cfg["MAX_PREFILL"]),
            "--cuda-graph-max-bs-decode",
            str(cfg["CUDAGRAPH_MAXBS"]),
            "--cuda-graph-bs-decode",
            *map(str, graph_bs),
            "--mamba-ssm-dtype",
            cfg["SSM_DTYPE"],
            "--max-mamba-cache-size",
            str(cfg["MAMBA_CACHE"]),
            "--mamba-radix-cache-strategy",
            cfg["MAMBA_RADIX"],
            "--mamba-track-interval",
            "64",
            "--mamba-backend",
            cfg["LINEAR_BACKEND"],
            "--linear-attn-decode-backend",
            cfg["LINEAR_BACKEND"],
            "--linear-attn-prefill-backend",
            cfg["LINEAR_BACKEND"],
            "--moe-runner-backend",
            "auto",
            "--ple-offload-embedding",
            "--trust-remote-code",
            "--mm-feature-transport",
            "cpu",
            "--image-processor-backend",
            "pil",
            "--reasoning-parser",
            "qwen3",
            "--tool-call-parser",
            "qwen3_coder",
            "--default-chat-template-kwargs",
            '{"preserve_thinking":true}',
            "--watchdog-timeout",
            "1800",
            "--schedule-policy",
            "lpm",
            "--warmups",
            "structured_output",
            "--enable-cache-report",
            "--enable-metrics",
            "--enable-request-time-stats-logging",
        ]
        if cfg["PREFETCH_CHECKPOINTS"]:
            args += ["--weight-loader-prefetch-checkpoints"]
        if cfg["DROP_CACHE_AFTER_LOAD"]:
            args += ["--weight-loader-drop-cache-after-load"]
        tmpl = Path(model_dir_str, "chat_template.jinja")
        if tmpl.is_file():
            args += ["--chat-template", str(tmpl)]
        if not cfg["AUTOTUNE"]:
            args += ["--disable-flashinfer-autotune"]
        if cfg["GDN_MTP_CACHE_MODE"]:
            args += ["--gdn-mtp-cache-mode", cfg["GDN_MTP_CACHE_MODE"]]
        if cfg["SPEC"]:
            args += [
                "--speculative-algorithm",
                "NEXTN",
                "--speculative-num-steps",
                str(cfg["SPEC_STEPS"]),
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                str(cfg["SPEC_STEPS"] + 1),
                "--speculative-draft-model-path",
                str(draft_view),
                "--speculative-draft-model-quantization",
                "compressed-tensors",
                "--speculative-moe-runner-backend",
                "auto",
                "--speculative-draft-kv-cache-dtype",
                cfg["KVDTYPE"],
                "--speculative-accept-threshold-single",
                str(cfg["SPEC_ACCEPT_SINGLE"]),
                "--speculative-accept-threshold-acc",
                str(cfg["SPEC_ACCEPT_ACC"]),
            ]
            if cfg["FRSPEC"]:
                tok = find_unique(wheelhouse_dir, "hot_tokens_64k.pt", required=False)
                if tok is None:
                    tok = find_unique(wheelhouse_dir, "flash-next-64k.pt")
                assert tok is not None
                assert sha256(tok) == config.TOKEN_MAP_SHA, (
                    "Wrong FR-Spec map; use the map from the pinned Pennyroyal bundle"
                )
                assert sha256(Path(model_dir_str, "tokenizer.json")) == config.TOKENIZER_SHA, (
                    "Tokenizer differs from the FR-Spec map; set CFG['FRSPEC']=False"
                )
                args += ["--speculative-token-map", str(tok)]

        self.args, self.env = args, env
        return args, env

    def launch(self) -> subprocess.Popen:
        assert self.args is not None and self.env is not None, "Call prepare() before launch()"
        with open(self.log, "ab", buffering=0) as logf:
            self.proc = subprocess.Popen(
                self.args,
                env=self.env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(f"SGLang pid {self.proc.pid} -> {self.log} (launched at {time.time() - self.start_time:.0f}s)")
        return self.proc

    def kill(self) -> None:
        with contextlib.suppress(Exception):
            if self.proc is not None and self.proc.poll() is None:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=60)

    def start_background(self, model_dir: Path | str, draft_model_dir: Path | str | None, wheelhouse_dir: Path | str) -> None:
        """Precache wheelhouse, prepare SGLang environment, stream weights, and launch server."""
        if self.healthy():
            print("Flash-Next server already running; reusing it")
            return
        precache(str(wheelhouse_dir))
        self.prepare(model_dir, draft_model_dir, wheelhouse_dir)
        threading.Thread(
            target=precache,
            args=(str(model_dir), str(draft_model_dir or model_dir)),
            kwargs={"threads": 8},
            daemon=True,
        ).start()
        print("\n" + shlex.join(self.args or []) + "\n")
        self.launch()

    def pack_prebuilt_cache(self, working_dir: Path | str | None = None) -> Path | None:
        """Pack /tmp/sgl-intel venv + SM120 cache for fast reuse on future Kaggle runs."""
        if not (Path(self.venv).is_dir() and Path(self.prefix, "cache").is_dir()):
            return None
        out_dir = Path(working_dir or config.WORKING_DIR)
        t_pack = time.time()
        if shutil.which("zstd"):
            out_tar = out_dir / "sgl-intel-prebuilt.tar.zst"
            tar_cmd = f'tar -I "zstd -3 -T0" -cf {out_tar} -C {self.prefix} venv cache'
        elif shutil.which("pigz"):
            out_tar = out_dir / "sgl-intel-prebuilt.tar.gz"
            tar_cmd = f'tar -I "pigz -1" -cf {out_tar} -C {self.prefix} venv cache'
        else:
            out_tar = out_dir / "sgl-intel-prebuilt.tar"
            tar_cmd = f"tar -cf {out_tar} -C {self.prefix} venv cache"
        subprocess.run(tar_cmd, shell=True, check=True)
        print(f"packed {out_tar} in {time.time() - t_pack:.1f}s ({out_tar.stat().st_size / 1e9:.2f} GB)")
        return out_tar
