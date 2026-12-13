"""Deterministic C99 and Python tests for split-TU cold compile diet, prewarm ordering, and fused hot-TU BPE parity."""

from __future__ import annotations

import ast
import base64
import ctypes
import json
import os
import shutil
import subprocess
import zlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer

import halo.data.pipeline.fast_text_prep as ftp
from halo.data.pipeline.native_bpe import engine
from tests.common.repo import REPO_ROOT

_NATIVE_BPE_DIR = REPO_ROOT / "halo" / "data" / "pipeline" / "native_bpe"
_CSRC_DIR = _NATIVE_BPE_DIR / "csrc"
_ENGINE_PY = _NATIVE_BPE_DIR / "engine.py"
_UNICODE_LUT_PY = _NATIVE_BPE_DIR / "unicode_lut.py"
_PREP_TOOL_PY = REPO_ROOT / "halo" / "data" / "preprocessed" / "prepare_dataset_tool.py"


def _find_c_compiler() -> str | None:
    for candidate in ("cc", "gcc", "clang"):
        found = shutil.which(candidate)
        if found is not None:
            return found
    return None


def _parse_tu_specs_from_engine() -> list[tuple[str, str]]:
    tree = ast.parse(_ENGINE_PY.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_TU_SPECS":
                    specs = ast.literal_eval(node.value)
                    return [(str(src), str(opt)) for src, opt in specs]
    raise AssertionError("_TU_SPECS not found in engine.py")


def _write_unicode_lut_bin(path: Path) -> None:
    namespace: dict[str, object] = {}
    exec(_UNICODE_LUT_PY.read_text(encoding="utf-8"), namespace)
    b64 = namespace["_UNICODE16_LUT_ZLIB_B64"]
    assert isinstance(b64, str)
    raw = zlib.decompress(base64.b64decode(b64))
    assert len(raw) == 4352 + 36864
    path.write_bytes(raw)


def test_prepare_dataset_tool_starts_prewarm_before_partial_state() -> None:
    """Verify run_dataset_preparation starts prewarm_fast_text_engine() before PartialState() and guards WORLD_SIZE."""
    source = _PREP_TOOL_PY.read_text(encoding="utf-8")
    tree = ast.parse(source)
    run_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_dataset_preparation":
            run_fn = node
            break
    assert run_fn is not None, "run_dataset_preparation not found"

    prewarm_line: int | None = None
    partial_state_line: int | None = None
    for node in ast.walk(run_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "prewarm_fast_text_engine" and prewarm_line is None:
                prewarm_line = node.lineno
            elif node.func.id == "PartialState" and partial_state_line is None:
                partial_state_line = node.lineno

    assert prewarm_line is not None, "prewarm_fast_text_engine() call missing"
    assert partial_state_line is not None, "PartialState() call missing"
    assert prewarm_line < partial_state_line, (
        f"Expected prewarm_fast_text_engine() (line {prewarm_line}) before PartialState() (line {partial_state_line})"
    )
    assert "_is_single_process_env" in source
    assert "WORLD_SIZE" in source


def test_all_split_tus_compile_strict_c99_with_portable_flags_and_link(tmp_path: Path) -> None:
    """Every TU in engine._TU_SPECS compiles strictly under ISO C99 -Wall -Wextra -Werror and links cleanly."""
    compiler = _find_c_compiler()
    if compiler is None:
        pytest.skip("no C compiler available")

    specs = _parse_tu_specs_from_engine()
    assert len(specs) >= 11
    engine_src = _ENGINE_PY.read_text(encoding="utf-8")
    assert "-fno-asynchronous-unwind-tables" in engine_src
    assert "-fno-ident" in engine_src

    objs: list[str] = []
    for src_name, opt_flag in specs:
        c_path = _CSRC_DIR / src_name
        assert c_path.is_file(), f"Missing TU {c_path}"
        o_path = tmp_path / src_name.replace(".c", ".o")
        cmd = [
            compiler,
            "-std=c99",
            opt_flag,
            "-pipe",
            "-pthread",
            "-fPIC",
            "-fno-asynchronous-unwind-tables",
            "-fno-ident",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(_CSRC_DIR),
            "-c",
            str(c_path),
            "-o",
            str(o_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{src_name} ({opt_flag}) failed strict C99 compile:\n{proc.stderr}"
        objs.append(str(o_path))

    so_path = tmp_path / "libnative_bpe_wave2.so"
    link = subprocess.run([compiler, "-pthread", "-shared", *objs, "-o", str(so_path)], capture_output=True, text=True)
    assert link.returncode == 0, f"Shared link failed:\n{link.stderr}"
    lib = ctypes.CDLL(str(so_path))
    for sym in (
        "hbpe_init_unicode_lut",
        "hbpe_load_tokenizer",
        "hbpe_scan_row_classify",
        "hbpe_encode_ascii_row",
        "hbpe_encode_utf8_row",
        "hbpe_encode_added_split_row",
        "hbpe_snappy_decompress",
        "hbpe_tokenize_parquet_bfd",
    ):
        assert hasattr(lib, sym), f"Missing exported symbol {sym}"


def test_fused_hot_tu_encode_matches_piece_by_piece_across_pretok_families(tmp_path: Path) -> None:
    """Verify fused hbpe_encode_ascii_row/utf8_row matches standalone pretok+BPE across Mistral/O200K/CL100K/added."""
    compiler = _find_c_compiler()
    if compiler is None:
        pytest.skip("no C compiler available")

    lut_bin = tmp_path / "u16_lut.bin"
    _write_unicode_lut_bin(lut_bin)

    c_src = r"""
#include "hbpe_common.h"

/* Minimal synthetic ByteLevel tokenizer with merges, ignore_merges toggle, and plain added token. */
static void build_test_tok(hbpe_tokenizer_t *tok, hbpe_pretok_t pretok, uint8_t ignore_merges) {
    memset(tok, 0, sizeof(*tok));
    tok->norm = HBPE_NORM_NONE;
    tok->pretok = pretok;
    tok->ignore_merges = ignore_merges;
    tok->fast_flag[0] = HBPE_FF_FALLBACK;
    for (int i = 0; i < 4096; i++) tok->pair_bucket_head[i] = -1;
    for (int b = 0; b < 256; b++) {
        tok->byte_level_id[b] = b;
        tok->byte_level_len[b] = 1;
        tok->byte_level_utf8[b][0] = (uint8_t)b;
        tok->byte_level_utf8[b][1] = 0;
    }

    /* Simple merge table: (' ', 't') -> 300, (300, 'h') -> 301, (301, 'e') -> 302, ('\'', 's') -> 303 */
    static hbpe_merge_slot_t mslots[64];
    for (int i = 0; i < 64; i++) mslots[i].merged_id = -1;
    tok->merges_ht = mslots;
    tok->merges_ht_mask = 63;
    const int32_t pairs[4][3] = {
        {' ', 't', 300},
        {300, 'h', 301},
        {301, 'e', 302},
        {'\'', 's', 303},
    };
    for (int k = 0; k < 4; k++) {
        uint64_t key = ((uint64_t)(uint32_t)pairs[k][0] << 32) | (uint32_t)pairs[k][1];
        size_t idx = (size_t)hbpe_hash_pair(pairs[k][0], pairs[k][1]) & tok->merges_ht_mask;
        while (mslots[idx].merged_id >= 0) idx = (idx + 1) & tok->merges_ht_mask;
        mslots[idx] = (hbpe_merge_slot_t){key, (uint32_t)k, pairs[k][2]};
    }

    /* Enable static direct vocab for ignore_merges=1: direct hit for " the" -> 302 and " a" -> 304 */
    if (ignore_merges) {
        static int32_t ascii2[128 * 128];
        static hbpe_direct8_slot_t d8[64];
        static hbpe_direct16_slot_t d16[16];
        for (int i = 0; i < 128 * 128; i++) ascii2[i] = -1;
        memset(d8, 0, sizeof(d8));
        memset(d16, 0, sizeof(d16));
        ascii2[((size_t)' ' << 7) | 'a'] = 304;
        uint64_t k_the = (uint64_t)' ' | ((uint64_t)'t' << 8) | ((uint64_t)'h' << 16) | ((uint64_t)'e' << 24);
        size_t idx = (size_t)(hbpe_hash_direct8(k_the, 4) >> 58U);
        d8[idx] = (hbpe_direct8_slot_t){k_the, 302, 4, {0, 0, 0}};
        tok->ascii2_id = ascii2;
        tok->direct8 = d8;
        tok->direct8_mask = 63U;
        tok->direct8_shift = 58U;
        tok->direct16 = d16;
        tok->direct16_mask = 15U;
        tok->direct16_shift = 60U;
        tok->max_raw_vocab_len = 4;
        tok->has_direct_vocab = 1;
    }
}

static size_t ref_encode_piece_ids(const hbpe_tokenizer_t *tok, const uint8_t *p, size_t n, int32_t *out) {
    if (n == 2 && tok->has_direct_vocab && ((p[0] | p[1]) < 0x80U)) {
        int32_t did = tok->ascii2_id[((size_t)p[0] << 7) | p[1]];
        if (did >= 0) { out[0] = did; return 1; }
    }
    if (n == 4 && tok->has_direct_vocab && memcmp(p, " the", 4) == 0) {
        out[0] = 302;
        return 1;
    }
    for (size_t i = 0; i < n; i++) out[i] = (int32_t)p[i];
    size_t cur = n;
    for (;;) {
        uint32_t best_r = UINT32_MAX;
        int32_t best_id = -1;
        size_t best_pos = SIZE_MAX;
        for (size_t i = 0; i + 1 < cur; i++) {
            uint64_t key = ((uint64_t)(uint32_t)out[i] << 32) | (uint32_t)out[i + 1];
            size_t idx = (size_t)hbpe_hash_pair(out[i], out[i + 1]) & tok->merges_ht_mask;
            for (;;) {
                const hbpe_merge_slot_t *s = &tok->merges_ht[idx];
                if (s->merged_id < 0) break;
                if (s->key == key) {
                    if (s->rank < best_r) { best_r = s->rank; best_id = s->merged_id; best_pos = i; }
                    break;
                }
                idx = (idx + 1) & tok->merges_ht_mask;
            }
        }
        if (best_pos == SIZE_MAX) break;
        out[best_pos] = best_id;
        for (size_t i = best_pos + 1; i + 1 < cur; i++) out[i] = out[i + 1];
        cur--;
    }
    return cur;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    uint8_t lut[4352 + 36864];
    if (fread(lut, 1, sizeof(lut), f) != sizeof(lut)) { fclose(f); return 3; }
    fclose(f);
    if (!hbpe_init_unicode_lut(lut, 4352, lut + 4352, 36864)) return 4;

    const char *rows[] = {
        "the a the's don't 12345 !!!///\r\n   trailing  ",
        (" the a caf\xC3\xA9's \xE2\x80\x94 the a AB\xCC\x81" "C  \xC2\xA0\n the a abcdefghijklmno"),
        "1\xD9\xA3 12\xD9\xA3 123\xD9\xA3 the a",
    };

    const hbpe_pretok_t pretoks[3] = {HBPE_PRETOK_MISTRAL, HBPE_PRETOK_O200K, HBPE_PRETOK_CL100K};
    for (int pi = 0; pi < 3; pi++) {
        for (uint8_t ig = 0; ig <= 1; ig++) {
            hbpe_tokenizer_t tok;
            build_test_tok(&tok, pretoks[pi], ig);
            hbpe_worker_scratch_t sc;
            if (!hbpe_scratch_init(&sc)) return 10;

            for (size_t ri = 0; ri < sizeof(rows) / sizeof(rows[0]); ri++) {
                const uint8_t *s = (const uint8_t *)rows[ri];
                size_t len = strlen(rows[ri]);
                int is_ascii = 1;
                for (size_t k = 0; k < len; k++) if (s[k] >= 0x80U) is_ascii = 0;

                /* Reference piece-by-piece using exported hbpe_next_piece_* */
                int32_t ref_ids[1024];
                size_t ref_len = 0;
                for (size_t pos = 0; pos < len; ) {
                    size_t end = 0;
                    if (pretoks[pi] == HBPE_PRETOK_CL100K) {
                        end = is_ascii ? hbpe_next_piece_cl100k(s, pos, len) : hbpe_next_piece_cl100k_utf8(s, pos, len);
                    } else {
                        int is_o200k = (pretoks[pi] == HBPE_PRETOK_O200K);
                        end = is_ascii
                            ? hbpe_next_piece_mistral_or_o200k(s, pos, len, is_o200k)
                            : hbpe_next_piece_mistral_or_o200k_utf8(s, pos, len, is_o200k);
                    }
                    ref_len += ref_encode_piece_ids(&tok, s + pos, end - pos, ref_ids + ref_len);
                    pos = end;
                }
                ref_ids[ref_len++] = 999; /* eos_id */

                id_vec_t out = {0};
                size_t ostart = 0, ocount = 0;
                int ok = is_ascii
                    ? hbpe_encode_ascii_row(&tok, &sc, s, len, 4096, 999, 1, &out, &ostart, &ocount)
                    : hbpe_encode_utf8_row(&tok, &sc, s, len, 4096, 999, 1, &out, &ostart, &ocount);
                if (!ok || ocount != ref_len || memcmp(out.buf + ostart, ref_ids, ref_len * sizeof(int32_t)) != 0) {
                    fprintf(stderr, "FAIL fused parity pretok=%d ig=%u row=%zu ref_len=%zu got=%zu\n",
                            pi, ig, ri, ref_len, ocount);
                    free(out.buf);
                    hbpe_scratch_free(&sc);
                    return 20;
                }

                /* Also verify UTF-8 path matches ASCII path on pure-ASCII rows. */
                if (is_ascii) {
                    id_vec_t out_u = {0};
                    size_t ustart = 0, ucount = 0;
                    if (!hbpe_encode_utf8_row(&tok, &sc, s, len, 4096, 999, 1, &out_u, &ustart, &ucount) ||
                        ucount != ocount || memcmp(out_u.buf + ustart, out.buf + ostart, ocount * sizeof(int32_t)) != 0) {
                        fprintf(stderr, "FAIL utf8==ascii parity pretok=%d ig=%u row=%zu\n", pi, ig, ri);
                        free(out_u.buf);
                        free(out.buf);
                        hbpe_scratch_free(&sc);
                        return 21;
                    }
                    free(out_u.buf);
                }
                free(out.buf);
            }
            hbpe_scratch_free(&sc);
        }
    }
    return 0;
}
"""
    src_path = tmp_path / "test_fused_parity.c"
    exe_path = tmp_path / "test_fused_parity"
    src_path.write_text(c_src, encoding="utf-8")
    c_files = [
        _CSRC_DIR / "hbpe_bpe_core.c",
        _CSRC_DIR / "hbpe_cl100k.c",
        _CSRC_DIR / "hbpe_bpe_merge.c",
        _CSRC_DIR / "hbpe_bpe_gemma.c",
        _CSRC_DIR / "hbpe_pretok.c",
        _CSRC_DIR / "hbpe_pretok_utf8.c",
    ]
    cmd = [
        compiler,
        "-std=c99",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-asynchronous-unwind-tables",
        "-fno-ident",
        f"-I{_CSRC_DIR}",
        str(src_path),
        *(str(p) for p in c_files),
        "-o",
        str(exe_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"C99 compile failed:\n{proc.stderr}"
    run = subprocess.run([str(exe_path), str(lut_bin)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Fused parity failed (rc={run.returncode}):\n{run.stderr}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_idle_fork_preserves_inherited_rayon_env(monkeypatch):
    """Idle fork must not clear caller-inherited TOKENIZERS_PARALLELISM / RAYON_NUM_THREADS."""
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    monkeypatch.setenv("RAYON_NUM_THREADS", "7")
    assert not ftp._rayon_env_active_threads
    ftp._after_fork_child_rayon_lock()
    assert os.environ.get("TOKENIZERS_PARALLELISM") == "true"
    assert os.environ.get("RAYON_NUM_THREADS") == "7"


def test_active_scope_fork_forces_single_thread_and_restores(monkeypatch):
    """Forking inside an active _rayon_tokenizer_env scope forces TOKENIZERS_PARALLELISM=false in child."""
    monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.setattr(ftp, "_rayon_pool_initialized", False)
    monkeypatch.setattr(ftp, "_rayon_forked_after_init", False)
    with ftp._rayon_tokenizer_env(8):
        assert os.environ.get("TOKENIZERS_PARALLELISM") == "true"
        ftp._after_fork_child_rayon_lock()
        assert os.environ.get("TOKENIZERS_PARALLELISM") == "false"
    assert "TOKENIZERS_PARALLELISM" not in os.environ
    assert "RAYON_NUM_THREADS" not in os.environ


def test_publish_staged_split_dir_atomic_rollback_on_rename_error(tmp_path, monkeypatch):
    """Failed rename while publishing into an existing split must restore the old split untouched."""
    split_dir = tmp_path / "train"
    split_dir.mkdir()
    (split_dir / "data-00000-of-00001.arrow").write_bytes(b"old-shard")
    (split_dir / "state.json").write_text('{"old": true}')

    stage_dir = tmp_path / ".train.stream.test"
    stage_dir.mkdir()
    (stage_dir / "data-00000-of-00001.arrow").write_bytes(b"new-shard")
    (stage_dir / "state.json").write_text('{"new": true}')

    real_rename = os.rename
    calls = {"n": 0}

    def flaky_rename(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("injected second rename failure")
        return real_rename(src, dst)

    monkeypatch.setattr(os, "rename", flaky_rename)
    with pytest.raises(OSError, match="injected second rename failure"):
        ftp._publish_staged_split_dir(str(stage_dir), str(split_dir))

    assert (split_dir / "data-00000-of-00001.arrow").read_bytes() == b"old-shard"
    assert (split_dir / "state.json").read_text() == '{"old": true}'


def test_parquet_zstd_metadata_decline_warns_once(tmp_path, caplog):
    """Unsupported Parquet compression (ZSTD) must emit a warn-once message on metadata decline."""
    pq_path = tmp_path / "zstd.parquet"
    pq.write_table(pa.table({"text": ["hello world"]}), pq_path, compression="zstd")
    engine._warned_fallback_keys.clear()
    with caplog.at_level("WARNING", logger=engine.logger.name):
        assert engine._prepare_parquet_chunks(str(pq_path), "text") is None
        assert engine._prepare_parquet_chunks(str(pq_path), "text") is None
    warns = [r.getMessage() for r in caplog.records if "ZSTD" in r.getMessage()]
    assert len(warns) == 1


def test_child_new_rayon_scope_after_warm_fork_stays_single_threaded(monkeypatch):
    """A new _rayon_tokenizer_env(8) scope opened in a forked child after parent Rayon init stays false."""
    monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.setattr(ftp, "_rayon_pool_initialized", True)
    monkeypatch.setattr(ftp, "_rayon_forked_after_init", False)
    ftp._after_fork_child_rayon_lock()
    assert ftp._rayon_forked_after_init is True
    with ftp._rayon_tokenizer_env(8):
        assert os.environ.get("TOKENIZERS_PARALLELISM") == "false"
    assert "TOKENIZERS_PARALLELISM" not in os.environ


def test_parquet_unsupported_schema_decline_warns_once(tmp_path, caplog):
    """Unsupported Parquet column physical type (INT64) must emit a warn-once message."""
    pq_path = tmp_path / "int_col.parquet"
    pq.write_table(pa.table({"text": [1, 2, 3]}), pq_path)
    engine._warned_fallback_keys.clear()
    with caplog.at_level("WARNING", logger=engine.logger.name):
        assert engine._prepare_parquet_chunks(str(pq_path), "text") is None
        assert engine._prepare_parquet_chunks(str(pq_path), "text") is None
    warns = [r.getMessage() for r in caplog.records if "INT64" in r.getMessage()]
    assert len(warns) == 1


def _build_bytelevel_base_vocab() -> dict[str, int]:
    vocab: dict[str, int] = {}
    is_direct = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
    extra = 256
    for b in range(256):
        ch = chr(b) if b in is_direct else chr(extra)
        if b not in is_direct:
            extra += 1
        vocab[ch] = b
    return vocab


def _add_vocab_tok(vocab: dict[str, int], token: str) -> int:
    if token not in vocab:
        vocab[token] = len(vocab)
    return vocab[token]


_CL100K_PAT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _make_cl100k_json(vocab: dict[str, int], merges: list[list[str]]) -> dict[str, object]:
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": _CL100K_PAT}, "behavior": "Isolated", "invert": False},
                {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
            ],
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }


@pytest.mark.cpu
def test_verified_direct_vocab_rejects_unreachable_and_noncanonical_merges(tmp_path: Path) -> None:
    """Verified direct-vocab for ignore_merges=False must match HF Rust tokenizers on bare (no leading space)
    ByteLevel keys, unreachable/non-canonical merges (ByteLevel CL100K and Gemma Metaspace), and a
    boundary-sensitive U+017F ('ſ) contraction merge."""
    if _find_c_compiler() is None:
        pytest.skip("no C compiler available")
    assert engine.is_native_available(), "native_bpe failed to compile or load despite C99 compiler on PATH"

    bl_vocab = _build_bytelevel_base_vocab()
    for tok_s in (
        "ab",
        "cd",
        "abcd",
        "ef",
        "gh",
        "efgh",
        "abcdefgh",
        "abcdefghi",
        "xy",
        "pq",
        "rs",
        "qr",
        "pqr",
        "pqrs",
        "'s",
        "'\u00c5",
        "'\u00c5\u00bf",
        "\u00bfa",
        "bc",
        "abc",
    ):
        _add_vocab_tok(bl_vocab, tok_s)

    # Note: U+017F ('ſ') is UTF-8 bytes 0xC5 0xBF -> ByteLevel chars '\u00c5' ('Å') and '\u00bf' ('¿').
    # Merge ["\u00bf", "a"] -> "\u00bfa" has higher priority than ["a", "bc"] / ["b", "c"], so if
    # "'\u017f" is NOT kept together as a contraction piece, "\u017fabc" merges "\u00bf"+"a" into "\u00bfa".
    bl_merges = [
        ["a", "b"],
        ["c", "d"],
        ["ab", "cd"],
        ["e", "f"],
        ["g", "h"],
        ["ef", "gh"],
        ["abcd", "efgh"],
        ["abcdefgh", "i"],
        ["p", "q"],
        ["r", "s"],
        ["q", "r"],
        ["p", "qr"],
        ["pqr", "s"],
        ["'", "s"],
        ["'", "\u00c5"],
        ["'\u00c5", "\u00bf"],
        ["\u00bf", "a"],
        ["b", "c"],
        ["a", "bc"],
    ]
    bl_path = tmp_path / "cl100k_adversarial.json"
    bl_path.write_text(json.dumps(_make_cl100k_json(bl_vocab, bl_merges)), encoding="utf-8")

    gm_vocab: dict[str, int] = {"<unk>": 0, "\u2581": 1}
    for b in range(1, 128):
        if b != 0x20:
            _add_vocab_tok(gm_vocab, chr(b))
    for tok_s in (
        "\u2581a",
        "\u2581ab",
        "\u2581abcd",
        "cd",
        "ef",
        "gh",
        "efgh",
        "\u2581abcdefgh",
        "\u2581abcdefghi",
        "\u2581xy",
        "\u2581p",
        "\u2581pq",
        "rs",
        "qr",
        "\u2581pqr",
        "\u2581pqrs",
    ):
        _add_vocab_tok(gm_vocab, tok_s)
    gm_merges = [
        ["\u2581", "a"],
        ["\u2581a", "b"],
        ["c", "d"],
        ["\u2581ab", "cd"],
        ["e", "f"],
        ["g", "h"],
        ["ef", "gh"],
        ["\u2581abcd", "efgh"],
        ["\u2581abcdefgh", "i"],
        ["\u2581", "p"],
        ["\u2581p", "q"],
        ["r", "s"],
        ["q", "r"],
        ["\u2581p", "qr"],
        ["\u2581pqr", "s"],
    ]
    gm_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": False,
        },
        "post_processor": None,
        "decoder": {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": gm_vocab,
            "merges": gm_merges,
        },
    }
    gm_path = tmp_path / "gemma_adversarial.json"
    gm_path.write_text(json.dumps(gm_json), encoding="utf-8")

    # Include bare (no leading space) ByteLevel keys at start-of-string and post-newline as well as space-prefixed keys.
    bare_and_spaced_bl = [
        "xy",
        "pqrs",
        "abcd",
        "abcdefghi",
        "xy\npqrs\nabcd\nabcdefghi",
        "ab abcd abcdefghi xy pqrs",
        " ab abcd abcdefghi xy pqrs",
        "ab's xy pqrs abcd",
        "'\u017fabc",
        "word'\u017fabc",
    ]
    gm_samples = [
        "ab abcd abcdefghi xy pqrs",
        " ab abcd abcdefghi xy pqrs",
        "ab's xy pqrs abcd",
    ]

    for tok_path, rows, forbidden_ids in (
        (bl_path, bare_and_spaced_bl, {bl_vocab["xy"], bl_vocab["pqrs"], bl_vocab["\u00bfa"]}),
        (gm_path, gm_samples, {gm_vocab["\u2581xy"], gm_vocab["\u2581pqrs"]}),
    ):
        hf_tok = Tokenizer.from_file(str(tok_path))
        native_tok = engine.load_tokenizer(str(tok_path), num_threads=2)
        assert native_tok is not None
        try:
            arr = pa.array(rows, type=pa.string())
            out = engine.tokenize_arrow_batch(
                native_tok,
                arr,
                hf_tokenizer=None,
                max_length=None,
                eos_token_id=None,
                append_eos=False,
                truncate=False,
                num_threads=2,
            )
            got_rows = out["input_ids"].to_pylist()
            for text, got in zip(rows, got_rows, strict=True):
                expected = hf_tok.encode(text, add_special_tokens=False).ids
                assert got == expected, f"{tok_path.name} mismatch on {text!r}: got={got}, expected={expected}"
                assert forbidden_ids.isdisjoint(got), f"{tok_path.name} emitted forbidden id in {got}"
            if tok_path == bl_path:
                # Explicitly confirm the 'ſ contraction token was emitted (boundary-sensitive merge verified).
                assert bl_vocab["'\u00c5\u00bf"] in got_rows[-2]
                assert bl_vocab["'\u00c5\u00bf"] in got_rows[-1]
        finally:
            native_tok.close()


@pytest.mark.cpu
def test_verified_direct_vocab_threaded_build_over_4096_entries(tmp_path: Path) -> None:
    """Exercise the multi-threaded (>=4,096 vocab entries) verified direct-vocab builder in hbpe_direct_verify.c."""
    if _find_c_compiler() is None:
        pytest.skip("no C compiler available")
    assert engine.is_native_available(), "native_bpe failed to compile or load despite C99 compiler on PATH"

    vocab = _build_bytelevel_base_vocab()
    merges: list[list[str]] = []

    # Build >4,096 reachable 2-byte and 3-byte ASCII letter tokens so vocab_count exceeds the 4,096 pthread threshold.
    letters = "abcdefghijklmnopqrstuvwxyz"
    pairs: list[str] = []
    for a in letters:
        for b in letters:
            tok = a + b
            _add_vocab_tok(vocab, tok)
            merges.append([a, b])
            pairs.append(tok)
    for pair in pairs[:160]:
        for c in letters:
            tok = pair + c
            _add_vocab_tok(vocab, tok)
            merges.append([pair, c])

    # Add unreachable (no merge) and non-canonical bare keys at the tail of the >4,096-entry vocab.
    unreachable_bare = "ZZZZ"
    _add_vocab_tok(vocab, unreachable_bare)
    assert len(vocab) >= 4096

    tok_path = tmp_path / "cl100k_threaded_4k.json"
    tok_path.write_text(json.dumps(_make_cl100k_json(vocab, merges)), encoding="utf-8")

    rows = [
        "aaa aab abz ZZZZ",
        "ZZZZ",
        "aab\nzzz\nfea\nZZZZ",
        " hello world aaa bbb ccc ddd eee fff",
    ]
    hf_tok = Tokenizer.from_file(str(tok_path))
    native_tok = engine.load_tokenizer(str(tok_path), num_threads=4)
    assert native_tok is not None
    try:
        arr = pa.array(rows, type=pa.string())
        out = engine.tokenize_arrow_batch(
            native_tok,
            arr,
            hf_tokenizer=None,
            max_length=None,
            eos_token_id=None,
            append_eos=False,
            truncate=False,
            num_threads=4,
        )
        got_rows = out["input_ids"].to_pylist()
        for text, got in zip(rows, got_rows, strict=True):
            expected = hf_tok.encode(text, add_special_tokens=False).ids
            assert got == expected, f"threaded 4k vocab mismatch on {text!r}: got={got}, expected={expected}"
            assert vocab[unreachable_bare] not in got
    finally:
        native_tok.close()


@pytest.mark.cpu
def test_gemma_aliased_vocab_ids_and_isolated_parity(tmp_path: Path) -> None:
    """Gemma merge-adjacency cutting must stay bit-exact on aliased vocab IDs and isolated bytes."""
    if _find_c_compiler() is None:
        pytest.skip("no C compiler available")
    assert engine.is_native_available(), "native_bpe failed to compile or load despite C99 compiler on PATH"

    def _gemma_json(vocab: dict[str, int], merges: list[list[str]]) -> dict[str, object]:
        return {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [],
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"String": " "},
                "behavior": "MergedWithPrevious",
                "invert": False,
            },
            "post_processor": None,
            "decoder": {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
            "model": {
                "type": "BPE",
                "dropout": None,
                "unk_token": "<unk>",
                "continuing_subword_prefix": None,
                "end_of_word_suffix": None,
                "fuse_unk": False,
                "byte_fallback": True,
                "ignore_merges": False,
                "vocab": vocab,
                "merges": merges,
            },
        }

    # Case 1: aliased vocab IDs — x aliases a, y aliases b, and q aliases merged token cd.
    # Spelling-only adjacency misses (a, b) -> xy and (d, e) -> qe unless aliased IDs disable cutting.
    alias_vocab: dict[str, int] = {"<unk>": 0, "\u2581": 1}
    nid = 2
    for b in range(256):
        alias_vocab[f"<0x{b:02X}>"] = nid
        nid += 1
    for c in range(33, 127):
        ch = chr(c)
        if ch in ("x", "y", "q"):
            continue
        alias_vocab[ch] = nid
        nid += 1
    alias_vocab["x"] = alias_vocab["a"]
    alias_vocab["y"] = alias_vocab["b"]
    alias_vocab["xy"] = nid
    nid += 1
    alias_vocab["cd"] = nid
    alias_vocab["q"] = nid
    nid += 1
    alias_vocab["qe"] = nid
    alias_merges = [["x", "y"], ["c", "d"], ["q", "e"]]

    # Case 2: unique vocab IDs with an isolated ASCII byte ('z') that participates in zero merges,
    # exercising the reachable HBPE_GEMMA_BC_ISOLATED fast path alongside ASCII and UTF-8 bytes.
    iso_vocab: dict[str, int] = {"<unk>": 0, "\u2581": 1}
    iid = 2
    for b in range(256):
        iso_vocab[f"<0x{b:02X}>"] = iid
        iid += 1
    for c in range(33, 127):
        iso_vocab[chr(c)] = iid
        iid += 1
    iso_vocab["ab"] = iid
    iid += 1
    iso_vocab["\u2581ab"] = iid
    iso_merges = [["a", "b"], ["\u2581", "ab"]]

    cases = [
        (
            "gemma_aliased_ids.json",
            _gemma_json(alias_vocab, alias_merges),
            ["ab", " ab ", "a b", "ab xy ab", "cabd", "cde", " cde ab "],
            {
                "ab": [alias_vocab["xy"]],
                "cde": [alias_vocab["qe"]],
            },
        ),
        (
            "gemma_isolated_byte.json",
            _gemma_json(iso_vocab, iso_merges),
            ["z", "zz", "azb", "z ab z", "z caf\u00e9 z", "caf\u00e9z ab"],
            {},
        ),
    ]

    for fname, payload, rows, must_equal in cases:
        tok_path = tmp_path / fname
        tok_path.write_text(json.dumps(payload), encoding="utf-8")
        hf_tok = Tokenizer.from_file(str(tok_path))
        native_tok = engine.load_tokenizer(str(tok_path), num_threads=2)
        assert native_tok is not None
        try:
            arr = pa.array(rows, type=pa.string())
            out = engine.tokenize_arrow_batch(
                native_tok,
                arr,
                hf_tokenizer=None,
                max_length=None,
                eos_token_id=None,
                append_eos=False,
                truncate=False,
                num_threads=2,
            )
            got_rows = out["input_ids"].to_pylist()
            for text, got in zip(rows, got_rows, strict=True):
                expected = hf_tok.encode(text, add_special_tokens=False).ids
                assert got == expected, f"{fname} mismatch on {text!r}: got={got}, expected={expected}"
                if text in must_equal:
                    assert got == must_equal[text], f"{fname} unexpected canonical ids for {text!r}: {got}"
        finally:
            native_tok.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
