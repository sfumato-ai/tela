#!/usr/bin/env python3
"""Source-level parity gate verifying CUDA and Vulkan CLI flags stay aligned."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VULKAN_ONLY_ALLOWLIST: dict[str, set[str]] = {
    "doctor": set(),
    "decode": set(),
    "pull": set(),
    "quantize": {"group-size"},
    "refmod": set(),
    "serve": {"group-size"},
    "render": {"group-size", "fps", "tokens", "kv-cache"},
}


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _extract_option_defs(rel: str) -> set[str]:
    text = _read(rel)
    m = re.search(r"option_defs\(\)\s*noexcept\s*\{(.*?)\n\}", text, re.S)
    if not m:
        return set()
    body = m.group(1)
    keys = set(re.findall(r'\{\s*"([a-z0-9-]+)"\s*,', body))
    keys |= set(re.findall(r'\.key\s*=\s*"([a-z0-9-]+)"', body))
    return keys


def _extract_key_eq_checks(text: str, var_names: tuple[str, ...]) -> set[str]:
    pat = r"\b(?:" + "|".join(var_names) + r')\s*==\s*"(?:--)?([a-z0-9-]+)"'
    return set(re.findall(pat, text))


def _extract_string_array(text: str, fn_name: str) -> set[str]:
    m = re.search(rf"bool\s+{re.escape(fn_name)}\s*\([^)]*\)\s*noexcept\s*\{{(.*?)\n\}}", text, re.S)
    assert m, f"missing {fn_name} in vk/flags.h"
    return set(re.findall(r'"([a-z0-9-]+)"', m.group(1)))


def _cuda_flags() -> dict[str, set[str]]:
    engine_opts = _extract_option_defs("native/src/engine/options.cpp")
    h3_opts = _extract_option_defs("native/src/models/h3/options.cpp")
    ideogram4_opts = _extract_option_defs("native/src/models/ideogram4/options.cpp")
    all_engine_model = engine_opts | h3_opts | ideogram4_opts

    doctor_src = _read("native/apps/tela/doctor.h")
    doctor_run = doctor_src[doctor_src.index("namespace doctor") :]
    doctor_flags = _extract_key_eq_checks(doctor_run, ("flag",))

    decode_src = _read("native/apps/tela/decode.cpp")
    decode_parse = decode_src[decode_src.index("ParsedArgs parse_args") : decode_src.index("int run(")]
    video_encode_flags = {"crf", "pix-fmt", "video-codec", "video-preset"}
    decode_opt_flags = {
        "models", "device", "vram-budget", "ram-budget", "spill-dir", "quant",
        "vae", "video-vae", "video-vae-decode", "image-vae", "audio-vae",
    }
    decode_flags = _extract_key_eq_checks(decode_parse, ("key",)) | video_encode_flags | decode_opt_flags

    pull_src = _read("native/apps/tela/pull.cpp")
    pull_parse = pull_src[pull_src.index("PullCli parse_args") : pull_src.index("void print_list")]
    pull_flags = _extract_key_eq_checks(pull_parse, ("key",))

    quantize_src = _read("native/apps/tela/quantize.cpp")
    quantize_flags = _extract_key_eq_checks(quantize_src, ("key",)) | all_engine_model

    refmod_src = _read("native/apps/tela/refmod.cpp")
    refmod_flags = _extract_key_eq_checks(refmod_src, ("key",)) | all_engine_model

    serve_src = _read("native/apps/tela/serve/http.cpp")
    serve_parse = serve_src[serve_src.index("ServeConfig parse_serve_args") :]
    video_encode_flags = {"crf", "pix-fmt", "video-codec", "video-preset"}
    serve_flags = _extract_key_eq_checks(serve_parse, ("key",)) | video_encode_flags | all_engine_model

    render_src = _read("native/apps/tela/render.cpp")
    render_parse = render_src[render_src.index("RenderCli parse_args") : render_src.index("struct ProbedCliTarget")]
    render_flags = _extract_key_eq_checks(render_parse, ("norm",)) | all_engine_model

    return {
        "doctor": doctor_flags,
        "decode": decode_flags,
        "pull": pull_flags,
        "quantize": quantize_flags,
        "refmod": refmod_flags,
        "serve": serve_flags,
        "render": render_flags,
    }


def _vulkan_flags() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    flags_h = _read("native/apps/tela/vk/flags.h")
    eng_compat = _extract_string_array(flags_h, "is_cuda_engine_or_model_option")
    q_compat = _extract_string_array(flags_h, "is_cuda_only_quantize_flag") | eng_compat
    rm_compat = _extract_string_array(flags_h, "is_cuda_only_refmod_flag") | eng_compat
    sv_compat = _extract_string_array(flags_h, "is_cuda_only_serve_flag") | eng_compat
    rn_compat = _extract_string_array(flags_h, "is_cuda_only_render_flag") | eng_compat

    main_vk = _read("native/apps/tela/main_vk.cpp")
    doctor_vk = main_vk[main_vk.index("int run_doctor") : main_vk.index("int main(")]
    vk_doctor = _extract_key_eq_checks(doctor_vk, ("flag",))

    decode_vk = _read("native/apps/tela/vk/decode.cpp")
    decode_vk = decode_vk[decode_vk.index("int run(") :]
    vk_decode = _extract_key_eq_checks(decode_vk, ("key",))

    pull_vk = _read("native/apps/tela/pull.cpp")
    pull_vk = pull_vk[pull_vk.index("PullCli parse_args") : pull_vk.index("void print_list")]
    vk_pull = _extract_key_eq_checks(pull_vk, ("key",))

    quant_vk = _read("native/apps/tela/vk/quantize.cpp")
    quant_vk = quant_vk[quant_vk.index("namespace quantize") :]
    vk_quant = _extract_key_eq_checks(quant_vk, ("key",))

    refmod_vk = _read("native/apps/tela/vk/refmod.cpp")
    refmod_vk = refmod_vk[refmod_vk.index("namespace refmod") :]
    vk_refmod = _extract_key_eq_checks(refmod_vk, ("key",))

    serve_vk = _read("native/apps/tela/vk/serve.cpp")
    serve_vk = serve_vk[serve_vk.index("namespace serve") : serve_vk.index("httplib::Server svr;")]
    vk_serve = _extract_key_eq_checks(serve_vk, ("key",))

    render_vk = _read("native/apps/tela/vk/render.cpp")
    render_vk = render_vk[render_vk.index("namespace render") : render_vk.index("if (has_width && !has_height)")]
    vk_render = _extract_key_eq_checks(render_vk, ("key",))

    direct = {
        "doctor": vk_doctor,
        "decode": vk_decode,
        "pull": vk_pull,
        "quantize": vk_quant,
        "refmod": vk_refmod,
        "serve": vk_serve,
        "render": vk_render,
    }
    compat = {
        "doctor": set(),
        "decode": set(),
        "pull": set(),
        "quantize": q_compat,
        "refmod": rm_compat,
        "serve": sv_compat,
        "render": rn_compat,
    }
    return direct, compat


def main() -> int:
    cuda = _cuda_flags()
    vk_direct, vk_compat = _vulkan_flags()
    errors: list[str] = []

    for cmd in ("doctor", "decode", "pull", "quantize", "refmod", "serve", "render"):
        recognized = vk_direct[cmd] | vk_compat[cmd]
        missing = sorted(cuda[cmd] - recognized)
        if missing:
            errors.append(f"{cmd}: CUDA flags unrecognized by Vulkan: {', '.join(missing)}")

        extra = sorted(vk_direct[cmd] - cuda[cmd] - VULKAN_ONLY_ALLOWLIST[cmd])
        if extra:
            errors.append(f"{cmd}: unallowlisted Vulkan-only flags: {', '.join(extra)}")

    if errors:
        print("CLI FLAG PARITY FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    counts = {cmd: len(cuda[cmd]) for cmd in cuda}
    print(f"cli_flag_parity: PASS ({counts})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
