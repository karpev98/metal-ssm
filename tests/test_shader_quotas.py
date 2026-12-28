from __future__ import annotations

import ast
import contextlib
import operator
import re
import subprocess
import tempfile
from importlib import resources
from pathlib import Path

import pytest

import metal_ssm
from metal_ssm.shader_cache import SpecializationKey, render_msl_source

HARD_THREADGROUP_LIMIT_BYTES = 32_768
FUSED_SHADER_LIMIT_BYTES = 24_576
CAUSAL_CONV1D_LIMIT_BYTES = 8_192
RMSNORM_GATED_LIMIT_BYTES = 1_024

MSL_TYPE_SIZES: dict[str, int] = {
    "bool": 1,
    "char": 1,
    "uchar": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "short": 2,
    "ushort": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "half": 2,
    "bfloat": 2,
    "int": 4,
    "uint": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "float": 4,
    "atomic_int": 4,
    "atomic_uint": 4,
    "atomic_float": 4,
    "half2": 4,
    "ushort2": 4,
    "short2": 4,
    "half4": 8,
    "ushort4": 8,
    "float2": 8,
    "uint2": 8,
    "int2": 8,
    "long": 8,
    "ulong": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "float4": 16,
    "uint4": 16,
    "int4": 16,
}


def has_xcrun_metal() -> bool:
    try:
        proc = subprocess.run(
            ["xcrun", "-sdk", "macosx", "--find", "metal"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0
    except FileNotFoundError:
        return False


def _shader_exists(shader_file: str) -> bool:
    try:
        target = resources.files("metal_ssm._shaders").joinpath(shader_file)
        return target.is_file()
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        return False


def _strip_c_comments(source: str) -> str:
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    source = re.sub(r"//[^\n]*", "", source)
    return source


def _safe_eval_int_expr(expr: str, symbols: dict[str, int]) -> int:
    cleaned = expr.strip()
    cleaned = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", cleaned)
    # Handle simple ternary `cond ? a : b`
    while "?" in cleaned and ":" in cleaned:
        m_tern = re.search(r"\(([^()?]+)\?([^():]+):([^()]+)\)", cleaned)
        if m_tern:
            c_val = _safe_eval_bool_or_int(m_tern.group(1), symbols)
            branch = m_tern.group(2) if c_val else m_tern.group(3)
            cleaned = cleaned[: m_tern.start()] + f"({branch})" + cleaned[m_tern.end() :]
        else:
            parts_q = cleaned.split("?", 1)
            parts_c = parts_q[1].split(":", 1)
            c_val = _safe_eval_bool_or_int(parts_q[0], symbols)
            cleaned = parts_c[0] if c_val else parts_c[1]

    # Handle min(a, b) / max(a, b)
    for fn_name, fn in (("min", min), ("max", max)):
        while True:
            m_fn = re.search(
                rf"\b(?:metal::)?{fn_name}\s*\(\s*([^,()]+)\s*,\s*([^,()]+)\s*\)",
                cleaned,
            )
            if not m_fn:
                break
            v1 = _safe_eval_int_expr(m_fn.group(1), symbols)
            v2 = _safe_eval_int_expr(m_fn.group(2), symbols)
            cleaned = cleaned[: m_fn.start()] + str(fn(v1, v2)) + cleaned[m_fn.end() :]

    for name, val in sorted(symbols.items(), key=lambda kv: -len(kv[0])):
        cleaned = re.sub(rf"\b{re.escape(name)}\b", str(val), cleaned)
    cleaned = cleaned.replace("/", "//")

    allowed_binops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.LShift: operator.lshift,
        ast.RShift: operator.rshift,
        ast.BitOr: operator.or_,
        ast.BitAnd: operator.and_,
    }
    allowed_unary = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def _eval_node(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_binops:
            return int(allowed_binops[type(node.op)](_eval_node(node.left), _eval_node(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_unary:
            return int(allowed_unary[type(node.op)](_eval_node(node.operand)))
        raise ValueError(f"Unsupported integer expression in MSL SRAM parser: {expr!r}")

    tree = ast.parse(cleaned, mode="eval")
    return _eval_node(tree)


def _safe_eval_bool_or_int(cond_str: str, symbols: dict[str, int]) -> bool:
    expr = cond_str.strip()
    expr = re.sub(
        r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)",
        lambda m: "1" if m.group(1) in symbols else "0",
        expr,
    )
    expr = re.sub(
        r"defined\s+([A-Za-z_]\w*)",
        lambda m: "1" if m.group(1) in symbols else "0",
        expr,
    )
    for k, v in sorted(symbols.items(), key=lambda kv: -len(kv[0])):
        expr = re.sub(rf"\b{re.escape(k)}\b", str(v), expr)
    expr = re.sub(r"\b[A-Za-z_]\w*\b", "0", expr)
    expr = expr.replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!(?!=)", " not ", expr)
    expr = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr)
    try:
        return bool(eval(expr, {"__builtins__": {}}, {}))
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError):
        return True


def _preprocess_simple_conditionals(source: str, symbols: dict[str, int]) -> str:
    lines = source.splitlines()
    out_lines: list[str] = []
    stack: list[tuple[bool, bool, bool]] = []

    for line in lines:
        stripped = line.strip()
        parent_active = stack[-1][2] if stack else True

        if stripped.startswith("#ifdef "):
            macro = stripped[len("#ifdef ") :].strip()
            cond = macro in symbols
            active = parent_active and cond
            stack.append((parent_active, cond, active))
            continue
        if stripped.startswith("#ifndef "):
            macro = stripped[len("#ifndef ") :].strip()
            cond = macro not in symbols
            active = parent_active and cond
            stack.append((parent_active, cond, active))
            continue
        if stripped.startswith("#if "):
            cond = _safe_eval_bool_or_int(stripped[len("#if ") :], symbols)
            active = parent_active and cond
            stack.append((parent_active, cond, active))
            continue
        if stripped.startswith("#elif ") and stack:
            p_active, taken, _ = stack.pop()
            if not p_active or taken:
                stack.append((p_active, True, False))
            else:
                cond = _safe_eval_bool_or_int(stripped[len("#elif ") :], symbols)
                stack.append((p_active, cond, cond))
            continue
        if stripped.startswith("#else") and stack:
            p_active, taken, _ = stack.pop()
            active = p_active and (not taken)
            stack.append((p_active, True, active))
            continue
        if stripped.startswith("#endif") and stack:
            stack.pop()
            continue

        if not parent_active:
            continue

        m_def = re.match(r"^#\s*define\s+([A-Za-z_]\w*)\s+(.+)$", stripped)
        if m_def:
            name, val_expr = m_def.group(1), m_def.group(2).strip()
            if "(" not in name:
                try:
                    symbols[name] = _safe_eval_int_expr(val_expr, symbols)
                except (SyntaxError, ValueError, ZeroDivisionError):
                    symbols[name] = 1
            continue
        m_def_flag = re.match(r"^#\s*define\s+([A-Za-z_]\w*)$", stripped)
        if m_def_flag:
            symbols[m_def_flag.group(1)] = 1
            continue
        m_undef = re.match(r"^#\s*undef\s+([A-Za-z_]\w*)$", stripped)
        if m_undef:
            symbols.pop(m_undef.group(1), None)
            continue

        out_lines.append(line)

    return "\n".join(out_lines)


def _extract_functions(clean_src: str) -> dict[str, str]:
    funcs: dict[str, str] = {}
    sig_pattern = re.compile(
        r"(?:\[\[kernel\]\]\s+|kernel\s+|inline\s+|static\s+)*"
        r"(?:void|bool|float|float2|float4|half|bfloat|ushort|uchar|"
        r"uint|uint2|uint4|int|IOStorageT)\s+"
        r"([A-Za-z_]\w*)\s*\([^;{]*?\)\s*\{"
    )
    pos = 0
    while True:
        m = sig_pattern.search(clean_src, pos)
        if not m:
            break
        fn_name = m.group(1)
        brace_start = m.end() - 1
        depth = 0
        idx = brace_start
        while idx < len(clean_src):
            ch = clean_src[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    funcs[fn_name] = clean_src[brace_start + 1 : idx]
                    pos = idx + 1
                    break
            idx += 1
        else:
            break
    return funcs


def compute_static_threadgroup_bytes(
    msl_source: str,
    entry_name: str,
    io_dtype: str,
    tier: str,
) -> int:
    # Check both Metal 3.1 (310) and Metal 4.0 (400 on TIER_M5) and return the max
    versions = [310, 400] if tier == "TIER_M5" else [310]
    max_bytes = 0
    for metal_ver in versions:
        symbols: dict[str, int] = {"__METAL_VERSION__": metal_ver}
        no_comments = _strip_c_comments(msl_source)
        active_src = _preprocess_simple_conditionals(no_comments, symbols)

        for m_const in re.finditer(
            r"\b(?:static\s+)?constexpr\s+(?:uint|int|ushort|size_t|uint32_t)\s+"
            r"([A-Za-z_]\w*)\s*=\s*([^;]+);",
            active_src,
        ):
            cname, cexpr = m_const.group(1), m_const.group(2)
            with contextlib.suppress(SyntaxError, ValueError, ZeroDivisionError):
                symbols[cname] = _safe_eval_int_expr(cexpr, symbols)

        type_sizes = dict(MSL_TYPE_SIZES)
        type_sizes["IOStorageT"] = 4 if io_dtype == "fp32" else 2

        funcs = _extract_functions(active_src)
        if entry_name not in funcs and f"{entry_name}_impl" in funcs:
            target_root = f"{entry_name}_impl"
        else:
            target_root = entry_name

        visited: set[str] = set()
        stack = [target_root] if target_root in funcs else list(funcs.keys())
        total_bytes = 0

        tg_decl_re = re.compile(
            r"\bthreadgroup\s+([A-Za-z_]\w*)\s+([A-Za-z_]\w*)((?:\s*\[[^\]]+\])*)\s*;"
        )

        while stack:
            fn = stack.pop()
            if fn in visited or fn not in funcs:
                continue
            visited.add(fn)
            body = funcs[fn]

            local_symbols = dict(symbols)
            for m_const in re.finditer(
                r"\b(?:static\s+)?constexpr\s+(?:uint|int|ushort|size_t|uint32_t)\s+"
                r"([A-Za-z_]\w*)\s*=\s*([^;]+);",
                body,
            ):
                cname, cexpr = m_const.group(1), m_const.group(2)
                with contextlib.suppress(SyntaxError, ValueError, ZeroDivisionError):
                    local_symbols[cname] = _safe_eval_int_expr(cexpr, local_symbols)

            for m_tg in tg_decl_re.finditer(body):
                elem_type = m_tg.group(1)
                dims_str = m_tg.group(3)
                if elem_type not in type_sizes:
                    raise AssertionError(
                        f"Unknown MSL threadgroup element type {elem_type!r} in {fn}"
                    )
                elem_bytes = type_sizes[elem_type]
                count = 1
                for dim_match in re.finditer(r"\[([^\]]+)\]", dims_str):
                    dim_val = _safe_eval_int_expr(dim_match.group(1), local_symbols)
                    assert dim_val > 0
                    count *= dim_val
                total_bytes += elem_bytes * count

            for candidate_callee in funcs:
                if candidate_callee != fn and re.search(
                    rf"\b{re.escape(candidate_callee)}\s*\(", body
                ):
                    stack.append(candidate_callee)

        max_bytes = max(max_bytes, total_bytes)
    return max_bytes


def _phase1a_permutations() -> list[tuple[SpecializationKey, str, str, int]]:
    items: list[tuple[SpecializationKey, str, str, int]] = []
    for framework in ("mlx", "torch"):
        for tier in ("TIER_M1", "TIER_M2_M4", "TIER_M5"):
            for io_dtype in ("fp16", "bf16", "fp32"):
                for conv_width in (2, 3, 4):
                    for has_silu in (False, True):
                        for pass_kind, entry_name in (
                            ("fwd", "causal_conv1d_fwd"),
                            ("step", "causal_conv1d_step"),
                            ("bwd", "causal_conv1d_bwd_dx_dw"),
                        ):
                            key = SpecializationKey(
                                framework=framework,  # type: ignore[arg-type]
                                op_name="causal_conv1d",
                                pass_kind=pass_kind,
                                effective_tier=tier,
                                io_dtype=io_dtype,  # type: ignore[arg-type]
                                conv_width=conv_width,
                                has_silu=has_silu,
                            )
                            items.append(
                                (
                                    key,
                                    "causal_conv1d.metal",
                                    entry_name,
                                    CAUSAL_CONV1D_LIMIT_BYTES,
                                )
                            )
                for norm_before_gate in (False, True):
                    for pass_kind, entry_name in (
                        ("fwd", "rmsnorm_gated_fwd"),
                        ("bwd", "rmsnorm_gated_bwd"),
                    ):
                        key = SpecializationKey(
                            framework=framework,  # type: ignore[arg-type]
                            op_name="rmsnorm_gated",
                            pass_kind=pass_kind,
                            effective_tier=tier,
                            io_dtype=io_dtype,  # type: ignore[arg-type]
                            norm_before_gate=norm_before_gate,
                        )
                        items.append(
                            (
                                key,
                                "rmsnorm_gated.metal",
                                entry_name,
                                RMSNORM_GATED_LIMIT_BYTES,
                            )
                        )
    return items


def _ssm_and_deltanet_permutations() -> list[tuple[SpecializationKey, str, str, int]]:
    items: list[tuple[SpecializationKey, str, str, int]] = []
    if _shader_exists("varlen_tile_map.metal"):
        for framework in ("mlx", "torch"):
            key = SpecializationKey(
                framework=framework,  # type: ignore[arg-type]
                op_name="varlen_tile_map",
                pass_kind="fwd",
                effective_tier="TIER_M1",
                io_dtype="fp16",
            )
            items.append(
                (
                    key,
                    "varlen_tile_map.metal",
                    "build_varlen_tile_map",
                    HARD_THREADGROUP_LIMIT_BYTES,
                )
            )

    if _shader_exists("mamba2_ssd.metal"):
        for framework in ("mlx", "torch"):
            for tier in ("TIER_M1", "TIER_M2_M4", "TIER_M5"):
                for io_dtype in ("fp16", "bf16", "fp32"):
                    for head_dim, d_state in (
                        (64, 64),
                        (64, 128),
                        (128, 128),
                        (256, 128),
                        (64, 384),
                        (64, 512),
                    ):
                        for pass_kind, entry_name, limit in (
                            ("fwd", "mamba2_inter_chunk_scan_fwd", FUSED_SHADER_LIMIT_BYTES),
                            ("step", "mamba2_decode_step", FUSED_SHADER_LIMIT_BYTES),
                            ("quant_step", "mamba2_quant_decode_step", FUSED_SHADER_LIMIT_BYTES),
                            ("block_step", "mamba2_block_decode_step", FUSED_SHADER_LIMIT_BYTES),
                            ("bwd_dh_scan", "mamba2_bwd_dh_scan", FUSED_SHADER_LIMIT_BYTES),
                            ("bwd", "mamba2_recompute_bwd", HARD_THREADGROUP_LIMIT_BYTES),
                        ):
                            key = SpecializationKey(
                                framework=framework,  # type: ignore[arg-type]
                                op_name="mamba2_ssd",
                                pass_kind=pass_kind,
                                effective_tier=tier,
                                io_dtype=io_dtype,  # type: ignore[arg-type]
                                head_dim=head_dim,
                                d_state=d_state,
                                chunk_size=64,
                            )
                            items.append((key, "mamba2_ssd.metal", entry_name, limit))

                        if head_dim in (64, 128) and d_state in (64, 128):
                            fused_key = SpecializationKey(
                                framework=framework,  # type: ignore[arg-type]
                                op_name="mamba2_ssd",
                                pass_kind="fused_fwd",
                                effective_tier=tier,
                                io_dtype=io_dtype,  # type: ignore[arg-type]
                                head_dim=head_dim,
                                d_state=d_state,
                                chunk_size=64,
                            )
                            items.append(
                                (
                                    fused_key,
                                    "mamba2_ssd.metal",
                                    "mamba2_fused_chunk_fwd",
                                    FUSED_SHADER_LIMIT_BYTES,
                                )
                            )

    if _shader_exists("gated_deltanet.metal"):
        for framework in ("mlx", "torch"):
            for tier in ("TIER_M1", "TIER_M2_M4", "TIER_M5"):
                for io_dtype in ("fp16", "bf16", "fp32"):
                    for head_v_dim, head_k_dim in (
                        (64, 64),
                        (128, 128),
                        (256, 128),
                        (64, 384),
                        (64, 512),
                    ):
                        for pass_kind, entry_name, limit in (
                            ("wy_solve_fwd", "deltanet_wy_solve_fwd", FUSED_SHADER_LIMIT_BYTES),
                            ("fwd", "deltanet_inter_chunk_fwd", FUSED_SHADER_LIMIT_BYTES),
                            ("step", "deltanet_decode_step", FUSED_SHADER_LIMIT_BYTES),
                            ("quant_step", "deltanet_quant_decode_step", FUSED_SHADER_LIMIT_BYTES),
                            ("block_step", "deltanet_block_decode_step", FUSED_SHADER_LIMIT_BYTES),
                            ("bwd", "deltanet_recompute_bwd", HARD_THREADGROUP_LIMIT_BYTES),
                        ):
                            key = SpecializationKey(
                                framework=framework,  # type: ignore[arg-type]
                                op_name="gated_deltanet",
                                pass_kind=pass_kind,
                                effective_tier=tier,
                                io_dtype=io_dtype,  # type: ignore[arg-type]
                                head_dim=head_v_dim,
                                d_state=head_k_dim,
                                chunk_size=64,
                            )
                            items.append((key, "gated_deltanet.metal", entry_name, limit))

                        if head_v_dim in (64, 128) and head_k_dim in (64, 128):
                            fused_key = SpecializationKey(
                                framework=framework,  # type: ignore[arg-type]
                                op_name="gated_deltanet",
                                pass_kind="fused_fwd",
                                effective_tier=tier,
                                io_dtype=io_dtype,  # type: ignore[arg-type]
                                head_dim=head_v_dim,
                                d_state=head_k_dim,
                                chunk_size=64,
                            )
                            items.append(
                                (
                                    fused_key,
                                    "gated_deltanet.metal",
                                    "deltanet_fused_chunk_fwd",
                                    FUSED_SHADER_LIMIT_BYTES,
                                )
                            )

    if _shader_exists("rwkv7.metal"):
        for framework in ("mlx", "torch"):
            for tier in ("TIER_M1", "TIER_M2_M4", "TIER_M5"):
                for io_dtype in ("fp16", "bf16", "fp32"):
                    for head_dim in (32, 64, 128):
                        key = SpecializationKey(
                            framework=framework,  # type: ignore[arg-type]
                            op_name="rwkv7",
                            pass_kind="block_step",
                            effective_tier=tier,
                            io_dtype=io_dtype,  # type: ignore[arg-type]
                            head_dim=head_dim,
                        )
                        items.append(
                            (
                                key,
                                "rwkv7.metal",
                                "rwkv7_block_decode_step",
                                FUSED_SHADER_LIMIT_BYTES,
                            )
                        )

    if _shader_exists("rwkv4.metal"):
        for framework in ("mlx", "torch"):
            for tier in ("TIER_M1", "TIER_M2_M4", "TIER_M5"):
                for io_dtype in ("fp16", "bf16", "fp32"):
                    for pass_kind in ("fwd", "bwd"):
                        key = SpecializationKey(
                            framework=framework,  # type: ignore[arg-type]
                            op_name="rwkv4",
                            pass_kind=pass_kind,
                            effective_tier=tier,
                            io_dtype=io_dtype,  # type: ignore[arg-type]
                        )
                        items.append(
                            (key, "rwkv4.metal", f"rwkv4_{pass_kind}", HARD_THREADGROUP_LIMIT_BYTES)
                        )

    if _shader_exists("mlstm.metal"):
        for framework in ("mlx", "torch"):
            for tier in ("TIER_M1", "TIER_M2_M4", "TIER_M5"):
                for pass_kind in ("scan_fwd", "scan_bwd"):
                    key = SpecializationKey(
                        framework=framework,  # type: ignore[arg-type]
                        op_name="mlstm",
                        pass_kind=pass_kind,
                        effective_tier=tier,
                        io_dtype="fp32",
                    )
                    items.append(
                        (key, "mlstm.metal", f"mlstm_{pass_kind}", HARD_THREADGROUP_LIMIT_BYTES)
                    )

    if _shader_exists("slstm.metal"):
        for framework in ("mlx", "torch"):
            for tier in ("TIER_M1", "TIER_M2_M4", "TIER_M5"):
                for io_dtype in ("fp16", "bf16", "fp32"):
                    for head_dim in (1, 64, 1024):
                        for pass_kind in ("fwd", "bwd"):
                            key = SpecializationKey(
                                framework=framework,  # type: ignore[arg-type]
                                op_name="slstm",
                                pass_kind=pass_kind,
                                effective_tier=tier,
                                io_dtype=io_dtype,  # type: ignore[arg-type]
                                head_dim=head_dim,
                            )
                            items.append(
                                (
                                    key,
                                    "slstm.metal",
                                    f"slstm_{pass_kind}",
                                    HARD_THREADGROUP_LIMIT_BYTES,
                                )
                            )

    if _shader_exists("selective_scan.metal"):
        for framework in ("mlx", "torch"):
            for tier in ("TIER_M1", "TIER_M2_M4", "TIER_M5"):
                for io_dtype in ("fp16", "bf16", "fp32"):
                    for d_state in (4, 8, 16):
                        for pass_kind in ("fwd", "bwd", "step"):
                            key = SpecializationKey(
                                framework=framework,  # type: ignore[arg-type]
                                op_name="selective_scan",
                                pass_kind=pass_kind,
                                effective_tier=tier,
                                io_dtype=io_dtype,  # type: ignore[arg-type]
                                d_state=d_state,
                            )
                            items.append(
                                (
                                    key,
                                    "selective_scan.metal",
                                    f"selective_scan_{pass_kind}",
                                    HARD_THREADGROUP_LIMIT_BYTES,
                                )
                            )
                        for pass_kind, entry in (
                            ("conv", "mamba1_step_conv"),
                            ("block_step", "mamba1_step_ssm"),
                        ):
                            key = SpecializationKey(
                                framework=framework,  # type: ignore[arg-type]
                                op_name="mamba1_block_step",
                                pass_kind=pass_kind,
                                effective_tier=tier,
                                io_dtype=io_dtype,  # type: ignore[arg-type]
                                d_state=d_state,
                            )
                            items.append(
                                (key, "mamba1_step.metal", entry, HARD_THREADGROUP_LIMIT_BYTES)
                            )
    return items


class TestStaticThreadgroupQuotas:
    def test_all_phase1a_specializations_render_and_fit_sram_quotas(self) -> None:
        permutations = _phase1a_permutations()
        assert len(permutations) == 2 * 3 * 3 * (3 * 2 * 3 + 2 * 2)

        saw_nonzero_conv_sram = False
        saw_nonzero_norm_sram = False

        for key, shader_file, entry_name, op_limit in permutations:
            first, second = render_msl_source(
                key,
                shader_file=shader_file,
                entry_name=entry_name,
                mlx_body=f"// invoke {entry_name}_impl",
            )
            if key.framework == "mlx":
                msl_src = first
                assert "#define METAL_SSM_TORCH_KERNEL 0" in msl_src
                assert entry_name in second
            else:
                msl_src = first
                assert second == entry_name
                assert "#define METAL_SSM_TORCH_KERNEL 1" in msl_src

            assert '#include "common/' not in msl_src

            sram_bytes = compute_static_threadgroup_bytes(
                msl_src,
                entry_name=entry_name,
                io_dtype=key.io_dtype,
                tier=key.effective_tier,
            )
            if key.op_name == "causal_conv1d" and key.pass_kind == "fwd":
                saw_nonzero_conv_sram = saw_nonzero_conv_sram or (sram_bytes > 0)
            if key.op_name == "rmsnorm_gated" and key.pass_kind == "fwd":
                saw_nonzero_norm_sram = saw_nonzero_norm_sram or (sram_bytes > 0)

            assert sram_bytes <= HARD_THREADGROUP_LIMIT_BYTES, (
                f"{key} ({entry_name}) exceeded 32 KB limit: {sram_bytes} B"
            )
            assert sram_bytes <= op_limit, (
                f"{key} ({entry_name}) exceeded op SRAM quota {op_limit} B: {sram_bytes} B"
            )

        assert saw_nonzero_conv_sram, "Expected non-zero static SRAM in causal_conv1d_fwd"
        assert saw_nonzero_norm_sram, "Expected non-zero static SRAM in rmsnorm_gated_fwd"

    def test_all_ssm_and_deltanet_specializations_fit_sram_quotas(self) -> None:
        permutations = _ssm_and_deltanet_permutations()
        for key, shader_file, entry_name, op_limit in permutations:
            first, second = render_msl_source(
                key,
                shader_file=shader_file,
                entry_name=entry_name,
                mlx_body=f"// invoke {entry_name}_impl",
            )
            msl_src = first
            if key.framework == "torch":
                assert second == entry_name
            assert '#include "common/' not in msl_src

            sram_bytes = compute_static_threadgroup_bytes(
                msl_src,
                entry_name=entry_name,
                io_dtype=key.io_dtype,
                tier=key.effective_tier,
            )
            assert sram_bytes <= HARD_THREADGROUP_LIMIT_BYTES, (
                f"{key} ({entry_name}) exceeded 32 KB limit: {sram_bytes} B"
            )
            assert sram_bytes <= op_limit, (
                f"{key} ({entry_name}) exceeded op SRAM quota {op_limit} B: {sram_bytes} B"
            )

    def test_mlx_tensor_op_backward_body_fits_sram_quota(self) -> None:
        """The M5 tensor-op backward declares its threadgroup arrays in the MLX kernel body."""
        if not _shader_exists("mamba2_ssd_tc.metal"):
            pytest.skip("mamba2_ssd_tc.metal not present")
        from metal_ssm.mlx_backend.dispatch import _MLX_MAMBA2_TC_BWD_BODY

        checked = 0
        for io_dtype in ("fp16", "bf16", "fp32"):
            for head_dim in (64, 128):
                for d_state in (64, 128):
                    for relaxed in ("true", "false"):
                        for has_z in ("true", "false"):
                            key = SpecializationKey(
                                framework="mlx",
                                op_name="mamba2_ssd",
                                pass_kind=f"tc_bwd_r{int(relaxed == 'true')}_z{int(has_z == 'true')}",
                                effective_tier="TIER_M5",
                                io_dtype=io_dtype,  # type: ignore[arg-type]
                                head_dim=head_dim,
                                d_state=d_state,
                                chunk_size=64,
                            )
                            body = _MLX_MAMBA2_TC_BWD_BODY.format(relaxed=relaxed, has_z=has_z)
                            header, mlx_body = render_msl_source(
                                key,
                                shader_file="mamba2_ssd_tc.metal",
                                entry_name="mamba2_tc_bwd",
                                mlx_body=body,
                            )
                            assert '#include "common/' not in header
                            # MLX wraps the body in a generated [[kernel]]; mirror that here.
                            msl_src = f"{header}\nkernel void mamba2_tc_bwd() {{\n{mlx_body}\n}}\n"
                            sram_bytes = compute_static_threadgroup_bytes(
                                msl_src,
                                entry_name="mamba2_tc_bwd",
                                io_dtype=io_dtype,
                                tier="TIER_M5",
                            )
                            assert sram_bytes == 4 * (64 * 64 + 8 * 64 + head_dim + 1), (
                                f"{key}: unexpected tensor-op bwd SRAM {sram_bytes} B"
                            )
                            assert sram_bytes <= FUSED_SHADER_LIMIT_BYTES, (
                                f"{key}: tensor-op bwd exceeded {FUSED_SHADER_LIMIT_BYTES} B: "
                                f"{sram_bytes} B"
                            )
                            checked += 1
        assert checked == 3 * 2 * 2 * 2 * 2

    def test_mlx_deltanet_tensor_op_bodies_fit_sram_quota(self) -> None:
        """Gated DeltaNet tensor-op kernels declare SRAM in their MLX bodies."""
        if not _shader_exists("gated_deltanet_tc.metal"):
            pytest.skip("gated_deltanet_tc.metal not present")
        from metal_ssm.mlx_backend import dispatch as mlx_dispatch

        bodies = {
            "deltanet_tc_bwd_prep": (
                mlx_dispatch._MLX_DELTANET_TC_PREP_BODY,
                lambda k_dim: 4 * (64 * 64 + 12 * 64),
            ),
            "deltanet_tc_costate_scan": (
                mlx_dispatch._MLX_DELTANET_TC_COSTATE_BODY,
                lambda k_dim: 4 * k_dim * 32,
            ),
            "deltanet_tc_bwd_grad": (
                mlx_dispatch._MLX_DELTANET_TC_GRAD_BODY,
                lambda k_dim: 4 * (64 * 64 + 12 * 64),
            ),
            "deltanet_tc_fwd_prep": (
                mlx_dispatch._MLX_DELTANET_TC_FWD_PREP_BODY,
                lambda k_dim: 4 * (64 * 64 + 12 * 64),
            ),
            "deltanet_tc_fwd_scan": (
                mlx_dispatch._MLX_DELTANET_TC_FWD_SCAN_BODY,
                lambda k_dim: 4 * k_dim * 32,
            ),
        }
        checked = 0
        for io_dtype in ("fp16", "bf16", "fp32"):
            for v_dim in (64, 128):
                for k_dim in (64, 128):
                    for entry, (body_tmpl, expected) in bodies.items():
                        key = SpecializationKey(
                            framework="mlx",
                            op_name="gated_deltanet",
                            pass_kind=entry,
                            effective_tier="TIER_M5",
                            io_dtype=io_dtype,  # type: ignore[arg-type]
                            head_dim=v_dim,
                            d_state=k_dim,
                            chunk_size=64,
                        )
                        header, mlx_body = render_msl_source(
                            key,
                            shader_file="gated_deltanet_tc.metal",
                            entry_name=entry,
                            mlx_body=body_tmpl.format(relaxed="true"),
                        )
                        assert '#include "common/' not in header
                        msl_src = f"{header}\nkernel void {entry}() {{\n{mlx_body}\n}}\n"
                        # COSTATE_VT lives in the shader namespace; expose it to the evaluator.
                        msl_src = msl_src.replace("ma_dn_tc::COSTATE_VT", "32")
                        sram_bytes = compute_static_threadgroup_bytes(
                            msl_src, entry_name=entry, io_dtype=io_dtype, tier="TIER_M5"
                        )
                        assert sram_bytes == expected(k_dim), f"{key}: {sram_bytes} B"
                        assert sram_bytes <= FUSED_SHADER_LIMIT_BYTES, f"{key}: {sram_bytes} B"
                        checked += 1
        assert checked == 3 * 2 * 2 * 5


class TestOfflineAndRuntimeShaderCompilation:
    def test_xcrun_metal_offline_zero_register_spills(self) -> None:
        if not has_xcrun_metal():
            pytest.skip(
                "Full Xcode metal compiler (`xcrun -sdk macosx metal`) not installed; "
                "skipping offline GPU-target spill check while running live runtime checks."
            )

        tier_std = {
            "TIER_M1": "metal3.0",
            "TIER_M2_M4": "metal3.1",
            "TIER_M5": "metal3.1",
        }
        all_perms = _phase1a_permutations() + _ssm_and_deltanet_permutations()
        rep_entries = {
            "causal_conv1d_fwd",
            "rmsnorm_gated_fwd",
            "build_varlen_tile_map",
            "mamba2_inter_chunk_scan_fwd",
            "mamba2_fused_chunk_fwd",
            "deltanet_inter_chunk_fwd",
            "deltanet_fused_chunk_fwd",
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            checked = 0
            for key, shader_file, entry_name, _ in all_perms:
                if key.framework != "torch" or entry_name not in rep_entries:
                    continue
                msl_src, _ = render_msl_source(key, shader_file=shader_file, entry_name=entry_name)
                src_file = tmp_path / f"shader_{checked}.metal"
                air_file = tmp_path / f"shader_{checked}.air"
                src_file.write_text(msl_src, encoding="utf-8")

                proc = subprocess.run(
                    [
                        "xcrun",
                        "-sdk",
                        "macosx",
                        "metal",
                        f"-std={tier_std[key.effective_tier]}",
                        "-Werror",
                        # Shared headers define constants that only some shaders use.
                        "-Wno-unused-const-variable",
                        "-c",
                        str(src_file),
                        "-o",
                        str(air_file),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 0, (
                    f"xcrun metal compilation failed for {key}:\n{proc.stderr}"
                )
                combined_diag = (proc.stdout + "\n" + proc.stderr).lower()
                assert "spill" not in combined_diag, (
                    f"Detected register spill diagnostic for {key}:\n{proc.stderr}"
                )
                checked += 1
            assert checked > 0

    @pytest.mark.requires_torch_mps
    def test_live_torch_mps_compile_shader_across_supported_tiers(
        self, hardware_tier_override: str
    ) -> None:
        import torch

        compiled_count = 0
        for io_dtype in ("fp16", "bf16", "fp32"):
            for conv_width in (2, 3, 4):
                for has_silu in (False, True):
                    key = SpecializationKey(
                        framework="torch",
                        op_name="causal_conv1d",
                        pass_kind="fwd",
                        effective_tier=hardware_tier_override,
                        io_dtype=io_dtype,  # type: ignore[arg-type]
                        conv_width=conv_width,
                        has_silu=has_silu,
                    )
                    full_msl, entry_name = render_msl_source(
                        key,
                        shader_file="causal_conv1d.metal",
                        entry_name="causal_conv1d_fwd",
                    )
                    lib = torch.mps.compile_shader(full_msl)
                    assert hasattr(lib, entry_name)
                    assert hasattr(lib, "causal_conv1d_step")
                    assert hasattr(lib, "causal_conv1d_bwd_dx_dw")
                    compiled_count += 1

            for norm_before_gate in (False, True):
                key = SpecializationKey(
                    framework="torch",
                    op_name="rmsnorm_gated",
                    pass_kind="fwd",
                    effective_tier=hardware_tier_override,
                    io_dtype=io_dtype,  # type: ignore[arg-type]
                    norm_before_gate=norm_before_gate,
                )
                full_msl, entry_name = render_msl_source(
                    key,
                    shader_file="rmsnorm_gated.metal",
                    entry_name="rmsnorm_gated_fwd",
                )
                lib = torch.mps.compile_shader(full_msl)
                assert hasattr(lib, entry_name)
                assert hasattr(lib, "rmsnorm_gated_bwd")
                compiled_count += 1

        assert compiled_count == 3 * (3 * 2 + 2)

    @pytest.mark.requires_mlx
    def test_live_mlx_metal_kernel_compilation_across_supported_tiers(
        self, hardware_tier_override: str
    ) -> None:
        import mlx.core as mx

        dtype_map = {
            "fp16": mx.float16,
            "bf16": mx.bfloat16,
            "fp32": mx.float32,
        }
        assert metal_ssm.get_device_info().effective_tier == hardware_tier_override

        for io_name, mx_dtype in dtype_map.items():
            for conv_width in (2, 3, 4):
                for activation in ("none", "silu"):
                    x = mx.ones((1, 8, 8), dtype=mx_dtype) * 0.5
                    w = mx.ones((8, conv_width), dtype=mx_dtype) * 0.25
                    state = mx.zeros((1, 8, conv_width - 1), dtype=mx_dtype)

                    def loss_conv(
                        inp: mx.array, weight: mx.array, act: str = activation
                    ) -> mx.array:
                        y = metal_ssm.ops.causal_conv1d(
                            inp,
                            weight,
                            activation=act,  # type: ignore[arg-type]
                        )
                        return mx.sum(y.astype(mx.float32))

                    val, grads = mx.value_and_grad(loss_conv, argnums=(0, 1))(x, w)
                    step_out, next_state = metal_ssm.ops.causal_conv1d_update(
                        x[:, 0, :], state, w, activation=activation
                    )
                    mx.eval(val, grads[0], grads[1], step_out, next_state)
                    assert bool(mx.isfinite(val).item()), f"Non-finite conv output for {io_name}"

            for norm_before_gate in (False, True):
                x = mx.ones((2, 4, 64), dtype=mx_dtype) * 0.5
                z = mx.ones((2, 4, 64), dtype=mx_dtype) * 0.3
                nw = mx.ones((64,), dtype=mx_dtype)

                def loss_norm(
                    inp: mx.array,
                    gate: mx.array,
                    weight: mx.array,
                    nbg: bool = norm_before_gate,
                ) -> mx.array:
                    yn = metal_ssm.ops.rmsnorm_gated(inp, gate, weight, norm_before_gate=nbg)
                    return mx.sum(yn.astype(mx.float32))

                val, grads = mx.value_and_grad(loss_norm, argnums=(0, 1, 2))(x, z, nw)
                mx.eval(val, grads[0], grads[1], grads[2])
                assert bool(mx.isfinite(val).item()), f"Non-finite norm output for {io_name}"
