"""CPU tests for the ft-gpt-oss eval's vLLM path: request contract, HF-path parity, failures and the launch line."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.competition.ft_gpt_oss_datadoctor import eval_rewardbench_genrm as ev
from scripts.competition.ft_gpt_oss_datadoctor import serve_vllm
from scripts.competition.ft_gpt_oss_datadoctor.run_submission_eval import (
    DEFAULT_BASE_MODEL,
    DEFAULT_CHAT_TEMPLATE,
    DEFAULT_EXCLUDE_IDS,
    DEFAULT_VLLM_LORA_NAME,
    build_command_plan,
    main,
)

PAD, EOS, RETURN = 0, 2, 3
SPECIAL = {PAD, EOS, RETURN}


class _FakeTokenizer:
    """Character tokenizer: id = 10 + ord(c); EOS 2 and <|return|> 3 are the stop ids, PAD 0."""

    eos_token_id = EOS
    pad_token_id = PAD
    pad_token = "<pad>"
    eos_token = "<eos>"
    chat_template = "{{ messages }}"

    def convert_tokens_to_ids(self, token: str) -> int:
        return RETURN if token == "<|return|>" else -1

    def encode_text(self, text: str) -> list[int]:
        return [10 + ord(c) for c in text]

    def __call__(self, text: str, *, truncation: bool, max_length: int, add_special_tokens: bool) -> dict[str, Any]:
        assert add_special_tokens is False
        ids = self.encode_text(text)
        return {"input_ids": ids[:max_length] if truncation else ids}

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        return "".join(chr(i - 10) for i in ids if not (skip_special_tokens and i in SPECIAL))

    def apply_chat_template(self, msgs: list[dict[str, str]], add_generation_prompt: bool, tokenize: bool) -> str:
        assert tokenize is False
        text = "".join(f"<{m['role']}>{m['content']}" for m in msgs)
        return text + ("<assistant>" if add_generation_prompt else "")


ALWAYS_A = json.dumps({"critique": "c", "winner": "A", "slice": "chat_general", "confidence": 0.9})


class _StubVllm:
    """A local /v1 server: records every completion payload and answers with `reply(payload)`."""

    def __init__(self, reply: Callable[[dict[str, Any]], dict[str, Any]], models: list[dict[str, Any]]) -> None:
        self.reply = reply
        self.models = models
        self.payloads: list[dict[str, Any]] = []
        self.status_queue: list[int] = []
        self.lock = threading.Lock()
        self.closing = threading.Event()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def _send(self, code: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    self._send(200, {"data": stub.models})
                elif self.path == "/version":
                    self._send(200, {"version": "0.32.0"})
                else:
                    self._send(404, {"error": "no route"})

            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with stub.lock:
                    stub.payloads.append(payload)
                    code = stub.status_queue.pop(0) if stub.status_queue else 200
                if code != 200:
                    self._send(code, {"error": f"status {code}"})
                    return
                time.sleep(random.random() * 0.01)
                body = stub.reply(payload)
                if not stub.closing.is_set():
                    self._send(200, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.closing.set()
        self.server.shutdown()
        self.server.server_close()


def _choice(payload: dict[str, Any], gen: list[int], *, echo: bool = True) -> dict[str, Any]:
    choice: dict[str, Any] = {"text": "", "token_ids": gen, "finish_reason": "stop"}
    if echo:
        choice["prompt_token_ids"] = payload["prompt"]
    return {"choices": [choice]}


@pytest.fixture
def tok() -> _FakeTokenizer:
    return _FakeTokenizer()


@pytest.fixture
def served(tok: _FakeTokenizer) -> Iterator[_StubVllm]:
    def reply(payload: dict[str, Any]) -> dict[str, Any]:
        return _choice(payload, tok.encode_text(f"len={len(payload['prompt'])}") + [RETURN])

    stub = _StubVllm(reply, [{"id": "datadoctor", "root": "/adapters/dd", "parent": DEFAULT_BASE_MODEL}])
    yield stub
    stub.close()


def _gen(stub: _StubVllm, tok: _FakeTokenizer, prompts: list[str], **kw: Any) -> list[tuple[str, int, bool]]:
    opts = {"max_new_tokens": 64, "concurrency": 8, "timeout_s": 10.0, "retries": 2} | kw
    return ev._generate_vllm(stub.url, "datadoctor", tok, prompts, **opts)


def test_vllm_requests_carry_the_hf_paths_tokens_stop_ids_and_greedy(served: _StubVllm, tok: _FakeTokenizer) -> None:
    long_prompt = "x" * (ev.PROMPT_MAX_TOKENS + 50)
    out = _gen(served, tok, ["hi", long_prompt])
    assert [o[0] for o in out] == ["len=2", f"len={ev.PROMPT_MAX_TOKENS}"]
    sent = {len(p["prompt"]): p for p in served.payloads}
    assert sent[ev.PROMPT_MAX_TOKENS]["prompt"] == tok.encode_text(long_prompt)[: ev.PROMPT_MAX_TOKENS]
    for p in served.payloads:
        assert p["model"] == "datadoctor"
        assert p["temperature"] == 0.0 and p["n"] == 1 and p["max_tokens"] == 64
        assert p["repetition_penalty"] == 1.0 and p["presence_penalty"] == 0.0 and p["frequency_penalty"] == 0.0
        assert p["stop_token_ids"] == ev._resolve_eos_ids(tok) == [EOS, RETURN]
        assert p["return_token_ids"] is True and p["skip_special_tokens"] is True


def test_vllm_results_keep_prompt_order_under_concurrency(served: _StubVllm, tok: _FakeTokenizer) -> None:
    prompts = ["p" * n for n in range(1, 60)]
    out = _gen(served, tok, prompts, concurrency=16)
    assert [o[0] for o in out] == [f"len={n}" for n in range(1, 60)]


def test_vllm_decode_matches_the_hf_decode_on_the_same_ids(tok: _FakeTokenizer) -> None:
    capped = tok.encode_text("y" * 8)
    stub = _StubVllm(lambda p: _choice(p, capped), [{"id": "datadoctor"}])
    try:
        out = _gen(stub, tok, ["q"], max_new_tokens=8)
    finally:
        stub.close()
    assert out == [ev._decode_generated(tok, list(capped), {EOS, RETURN}, 8)] == [("y" * 8, 8, True)]


def test_vllm_refuses_a_server_that_does_not_echo_the_prompt_ids(tok: _FakeTokenizer) -> None:
    stub = _StubVllm(lambda p: _choice(p, [RETURN], echo=False), [{"id": "datadoctor"}])
    try:
        with pytest.raises(RuntimeError, match="did not echo the prompt token ids"):
            _gen(stub, tok, ["q"])
    finally:
        stub.close()


def test_vllm_4xx_fails_at_once_and_5xx_is_retried(served: _StubVllm, tok: _FakeTokenizer) -> None:
    served.status_queue = [503]
    assert _gen(served, tok, ["ok"], concurrency=1)[0][0] == "len=2"
    assert len(served.payloads) == 2
    served.status_queue = [400]
    with pytest.raises(RuntimeError, match="HTTP 400"):
        _gen(served, tok, ["bad"], concurrency=1)
    assert len(served.payloads) == 3


def test_wait_for_model_lists_what_the_server_serves(served: _StubVllm) -> None:
    assert ev._wait_for_vllm_model(served.url, "datadoctor", ready_timeout_s=1.0)["root"] == "/adapters/dd"
    with pytest.raises(RuntimeError, match=r"lists \['datadoctor'\], not 'other'"):
        ev._wait_for_vllm_model(served.url, "other", ready_timeout_s=0.0)


def test_server_url_forms_resolve_to_the_root() -> None:
    assert ev._resolve_vllm_base_url("http://h:8000/v1/") == "http://h:8000"
    assert ev._resolve_vllm_base_url(" https://h ") == "https://h"
    with pytest.raises(ValueError, match="http"):
        ev._resolve_vllm_base_url("h:8000")


def _write_rows(path: Path) -> None:
    rows = [
        {"row_id": f"r{i}", "subset": "Focus", "prompt": f"question {i}", "chosen": "good", "rejected": "bad"}
        for i in range(6)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_vllm_receipt_scores_like_the_in_process_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tok: _FakeTokenizer
) -> None:
    rows = tmp_path / "rows.jsonl"
    _write_rows(rows)
    common = ["--dataset-kind", "generic", "--mode", "swap", "--arm", "base", "--rewardbench", str(rows)]
    dry = tmp_path / "dry.json"
    assert ev.main([*common, "--dry-run", "always_a", "--out-receipt", str(dry)]) == 0

    stub = _StubVllm(lambda p: _choice(p, tok.encode_text(ALWAYS_A) + [RETURN]), [{"id": DEFAULT_BASE_MODEL}])
    monkeypatch.setattr(ev, "_load_tokenizer", lambda model_arg, rev, tmpl: (tok, model_arg, False))
    out = tmp_path / "vllm.json"
    try:
        args = [*common, "--model", DEFAULT_BASE_MODEL, "--out-receipt", str(out)]
        assert ev.main([*args, "--vllm-server-url", stub.url, "--vllm-model", DEFAULT_BASE_MODEL]) == 0
    finally:
        stub.close()

    got, ref = json.loads(out.read_text()), json.loads(dry.read_text())
    assert got["generation_engine"]["kind"] == "vllm"
    assert got["generation_engine"]["server_version"] == "0.32.0"
    assert ref["generation_engine"] == {"kind": "dry_run"}
    assert len(stub.payloads) == 12
    for key in ("primary_unseen", "all_items"):
        assert got["metrics"][key]["blind"] == ref["metrics"][key]["blind"]
        assert got["metrics"][key]["position_consistency"] == ref["metrics"][key]["position_consistency"]


def test_vllm_needs_a_served_name(tmp_path: Path) -> None:
    rows = tmp_path / "rows.jsonl"
    _write_rows(rows)
    with pytest.raises(ValueError, match="needs --vllm-model"):
        ev.main(
            [
                *("--dataset-kind", "generic", "--arm", "base", "--rewardbench", str(rows)),
                *("--out-receipt", str(tmp_path / "r.json"), "--vllm-server-url", "http://127.0.0.1:9"),
            ]
        )


def _plan(tmp_path: Path, **kw: Any) -> dict[str, dict[str, Any]]:
    adapter_dir = tmp_path / "local_adapter"
    adapter_dir.mkdir(exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": DEFAULT_BASE_MODEL}))
    steps = build_command_plan(
        arm="both",
        suite="rb2",
        model=str(adapter_dir),
        base_model=DEFAULT_BASE_MODEL,
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        chat_template=DEFAULT_CHAT_TEMPLATE,
        exclude_ids=DEFAULT_EXCLUDE_IDS,
        seeds=[17, 29, 43],
        max_new_tokens=1024,
        rb1_batch_size=24,
        rb2_batch_size=16,
        adapter_revision=None,
        expected_adapter_sha256=None,
        dry_run=True,
        gpus=4,
        **kw,
    )
    return {s["name"]: s for s in steps}


def _flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def test_plan_sends_each_arm_to_its_served_name_in_one_process(tmp_path: Path) -> None:
    steps = _plan(tmp_path, vllm_server_url="http://srv:8000", vllm_concurrency=64)
    assert _flag(steps["eval_rb2_base"]["cmd"], "--vllm-model") == DEFAULT_BASE_MODEL
    assert _flag(steps["eval_rb2_trained"]["cmd"], "--vllm-model") == DEFAULT_VLLM_LORA_NAME
    for arm in ("base", "trained"):
        step = steps[f"eval_rb2_{arm}"]
        assert "kind" not in step  # one client process even with 4 GPUs visible
        assert _flag(step["cmd"], "--vllm-server-url") == "http://srv:8000"
        assert _flag(step["cmd"], "--vllm-concurrency") == "64"


def test_plan_without_a_server_keeps_the_sharded_in_process_eval(tmp_path: Path) -> None:
    steps = _plan(tmp_path)
    for arm in ("base", "trained"):
        step = steps[f"eval_rb2_{arm}"]
        assert step["kind"] == "sharded_eval" and step["n_gpus"] == 4
        assert all("--vllm-server-url" not in sh["cmd"] for sh in step["shards"])


def test_eval_command_generates_on_the_vllm_server(tmp_path: Path) -> None:
    url = "http://127.0.0.1:9"
    args = _eval_command_argv(tmp_path, {"VLLM_SERVER_URL": url, "MODEL": DEFAULT_BASE_MODEL})
    assert _flag(args, "--vllm-server-url") == url
    assert _flag(args, "--suite") == "rb2"
    assert Path(_flag(args, "--work-dir")) == tmp_path / "datadoctor_gptoss"
    first = Path(_flag(args, "--out-dir"))
    assert first.parent == tmp_path / "datadoctor_gptoss" / "eval_out"
    again = _eval_command_argv(tmp_path, {"VLLM_SERVER_URL": url, "MODEL": DEFAULT_BASE_MODEL})
    assert first != Path(_flag(again, "--out-dir"))
    chosen = tmp_path / "requested output"
    custom = _eval_command_argv(tmp_path, {"OUT_DIR": str(chosen), "ENGINE": "hf", "MODEL": DEFAULT_BASE_MODEL})
    assert Path(_flag(custom, "--out-dir")) == chosen
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _eval_command_argv(tmp_path, {"MODEL": DEFAULT_BASE_MODEL})
    assert "Set VLLM_SERVER_URL" in exc.value.stderr


def _eval_command_argv(tmp_path: Path, env: dict[str, str]) -> list[str]:
    """Run the manifest launcher and capture its final argv before starting the evaluator."""
    root = Path(__file__).resolve().parents[2]
    command = yaml.safe_load((root / "competition" / "submission.yaml").read_text())["finetune"]["eval_command"]
    checkout = tmp_path / "checkout"
    launcher = Path("scripts/competition/ft_gpt_oss_datadoctor/reproduce.sh")
    (checkout / launcher).parent.mkdir(parents=True, exist_ok=True)
    for path in (launcher, launcher.with_name("output_paths.py")):
        (checkout / path).write_bytes((root / path).read_bytes())
    stub = tmp_path / "python"
    stub.write_text(
        f"""#!/bin/bash
if [[ $1 == -c ]]; then
    exec {shlex.quote(sys.executable)} "$@"
fi
printf '%s\\0' "$@"
""",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    out = subprocess.run(
        ["bash", "-c", command],
        cwd=checkout,
        env={**env, "PATH": f"{tmp_path}:{os.environ['PATH']}", "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    flag, module, *args = out.stdout.removesuffix("\0").split("\0")
    assert (flag, module) == ("-m", "scripts.competition.ft_gpt_oss_datadoctor.run_submission_eval")
    return args


@pytest.mark.parametrize(("seeds_env", "want"), [(None, [17, 29, 43]), ("5", [5]), ("3 1 4", [3, 1, 4])])
def test_eval_command_takes_the_seeds_from_seeds(
    seeds_env: str | None,
    want: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    env = {"MODEL": DEFAULT_BASE_MODEL, "VLLM_SERVER_URL": "http://127.0.0.1:9"}
    if seeds_env is not None:
        env["SEEDS"] = seeds_env
    monkeypatch.setenv("MODEL", DEFAULT_BASE_MODEL)
    main([*_eval_command_argv(tmp_path, env), "--dry-run"])
    evals = [s["cmd"] for s in json.loads(capsys.readouterr().out)["steps"] if s["name"].startswith("eval_")]
    assert evals
    for cmd in evals:
        start = cmd.index("--seeds") + 1
        end = next((i for i in range(start, len(cmd)) if cmd[i].startswith("--")), len(cmd))
        assert [int(v) for v in cmd[start:end]] == want
        assert _flag(cmd, "--vllm-server-url") == "http://127.0.0.1:9"


def _adapter(tmp_path: Path, weights: bytes, name: str = "adapter", alpha: int = 32) -> tuple[Path, str, str]:
    """A local adapter dir; returns (dir, adapter digest, weights SHA-256), the digest computed here from its definition:
    SHA-256 over the hex SHA-256s of adapter_config.json then adapter_model.safetensors."""
    adapter = tmp_path / name
    adapter.mkdir()
    cfg = json.dumps({"base_model_name_or_path": DEFAULT_BASE_MODEL, "lora_alpha": alpha}).encode()
    (adapter / "adapter_config.json").write_bytes(cfg)
    (adapter / "adapter_model.safetensors").write_bytes(weights)
    wsha = hashlib.sha256(weights).hexdigest()
    return adapter, hashlib.sha256((hashlib.sha256(cfg).hexdigest() + wsha).encode()).hexdigest(), wsha


def test_launch_line_serves_the_adapter_under_its_config_and_weights_digest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    adapter, digest, wsha = _adapter(tmp_path, b"weights")
    serve_vllm.main(["--adapter", str(adapter), "--print", "--port", "8123"])
    line = capsys.readouterr().out.split()
    assert line[:3] == ["vllm", "serve", DEFAULT_BASE_MODEL]
    assert _flag(line, "--revision") == ev.DEFAULT_BASE_REVISION
    assert _flag(line, "--max-model-len") == str(ev.PROMPT_MAX_TOKENS + 1024)
    assert _flag(line, "--lora-modules") == f"{DEFAULT_VLLM_LORA_NAME}-{digest[:12]}={adapter}"
    assert _flag(line, "--max-lora-rank") == "16" and _flag(line, "--generation-config") == "vllm"
    assert _flag(line, "--moe-backend") == "triton"
    assert _flag(line, "--port") == "8123"
    serve_vllm.main(["--adapter", str(adapter), "--expected-adapter-sha256", wsha, "--print"])
    with pytest.raises(ValueError, match="SHA-256"):
        serve_vllm.main(["--adapter", str(adapter), "--expected-adapter-sha256", "0" * 64, "--print"])
    # same weights, another lora_alpha: another adapter, another name
    other, other_digest, other_wsha = _adapter(tmp_path, b"weights", name="alpha16", alpha=16)
    assert other_wsha == wsha and other_digest != digest
    capsys.readouterr()
    serve_vllm.main(["--adapter", str(other), "--print"])
    assert (
        _flag(capsys.readouterr().out.split(), "--lora-modules")
        == f"{DEFAULT_VLLM_LORA_NAME}-{other_digest[:12]}={other}"
    )


def test_launch_fetches_a_hub_id_and_checks_it_against_the_published_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_fetch(**kw: Any) -> dict[str, str]:
        calls.append(kw)
        return {"adapter_config.json": "c" * 64, "adapter_model.safetensors": "ab" * 32}

    monkeypatch.setattr(serve_vllm, "fetch_adapter", fake_fetch)
    serve_vllm.main(["--adapter", "org/datadoctor", "--adapter-dir", str(tmp_path / "fetched"), "--print"])
    assert calls == [
        {
            "repo_id": "org/datadoctor",
            "out_dir": tmp_path / "fetched",
            "expected_weights_sha256": serve_vllm.EXPECTED_ADAPTER_WEIGHTS_SHA256,
        }
    ]
    digest = hashlib.sha256(("c" * 64 + "ab" * 32).encode()).hexdigest()
    line = capsys.readouterr().out.split()
    assert _flag(line, "--lora-modules") == f"{DEFAULT_VLLM_LORA_NAME}-{digest[:12]}={tmp_path / 'fetched'}"


def _trained_eval_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any, adapter: Path, url: str
) -> list[str]:
    """The trained arm's eval argv as the manifest eval_command plans it for MODEL=adapter on fresh generic items."""
    rows = tmp_path / "rows.jsonl"
    _write_rows(rows)
    env = {"MODEL": str(adapter), "VLLM_SERVER_URL": url, "ARM": "trained", "SUITE": "generic", "SEEDS": "17"}
    monkeypatch.setenv("MODEL", str(adapter))
    monkeypatch.setenv("TASKS", str(rows))
    main([*_eval_command_argv(tmp_path, env), "--dry-run"])
    (cmd,) = [s["cmd"] for s in json.loads(capsys.readouterr().out)["steps"] if s["name"] == "eval_generic_trained"]
    assert cmd[1:3] == ["-m", "scripts.competition.ft_gpt_oss_datadoctor.eval_rewardbench_genrm"]
    assert _flag(cmd, "--model") == str(adapter) and _flag(cmd, "--vllm-model") == DEFAULT_VLLM_LORA_NAME
    return cmd[3:]


@pytest.mark.parametrize(
    "served_as", ["right", "other_weights", "other_config", "bare_alias", "mixed", "mixed_prefix"]
)
def test_manifest_trained_arm_scores_only_the_adapter_model_hashes_to(
    served_as: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tok: _FakeTokenizer,
) -> None:
    adapter, digest, wsha = _adapter(tmp_path, b"retrained weights")
    _, w_digest, _ = _adapter(tmp_path, b"frozen weights", name="other_weights")
    _, c_digest, _ = _adapter(tmp_path, b"retrained weights", name="other_config", alpha=16)
    right = f"{DEFAULT_VLLM_LORA_NAME}-{digest[:12]}"
    listed = {
        "right": [right],
        "other_weights": [f"{DEFAULT_VLLM_LORA_NAME}-{w_digest[:12]}"],
        "other_config": [f"{DEFAULT_VLLM_LORA_NAME}-{c_digest[:12]}"],
        "bare_alias": [DEFAULT_VLLM_LORA_NAME],
        "mixed": [right, f"{DEFAULT_VLLM_LORA_NAME}-{w_digest[:12]}"],
        "mixed_prefix": [right, f"{DEFAULT_VLLM_LORA_NAME}_v2"],
    }[served_as]
    stub = _StubVllm(
        lambda p: _choice(p, tok.encode_text(ALWAYS_A) + [RETURN]), [{"id": i, "root": "/a"} for i in listed]
    )
    monkeypatch.setattr(ev, "_load_tokenizer", lambda model_arg, rev, tmpl: (tok, model_arg, True))
    try:
        argv = _trained_eval_argv(tmp_path, monkeypatch, capsys, adapter, stub.url)
        if served_as != "right":
            others = [i for i in listed if i != right]
            t0 = time.monotonic()
            with pytest.raises(RuntimeError, match=rf"serves \['{others[0]}'\], not '{right}'"):
                ev.main([*argv, "--vllm-ready-timeout-s", "3"])  # a timeout would say "does not serve", not "serves"
            assert time.monotonic() - t0 < 3.0  # refused on the first listing, not after the ready timeout
            assert stub.payloads == []
            return
        assert ev.main(argv) == 0
    finally:
        stub.close()
    engine = json.loads(Path(_flag(argv, "--out-receipt")).read_text())["generation_engine"]
    assert engine["served_model"] == right and engine["adapter_digest"] == digest
    assert engine["adapter_weights_sha256"] == wsha
    assert (
        engine["adapter_config_sha256"] == hashlib.sha256((adapter / "adapter_config.json").read_bytes()).hexdigest()
    )
    assert engine["max_eval_s"] == 7200.0
    assert len(stub.payloads) == 12 and {p["model"] for p in stub.payloads} == {right}


def _base_vllm_argv(rows: Path, out: Path, url: str, budget: str) -> list[str]:
    return [
        *("--dataset-kind", "generic", "--mode", "swap", "--arm", "base", "--rewardbench", str(rows)),
        *("--model", DEFAULT_BASE_MODEL, "--out-receipt", str(out)),
        *("--vllm-server-url", url, "--vllm-model", DEFAULT_BASE_MODEL, "--max-eval-s", budget),
    ]


def test_max_eval_s_stops_generation_once_it_is_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tok: _FakeTokenizer
) -> None:
    rows = tmp_path / "rows.jsonl"
    _write_rows(rows)
    stub = _StubVllm(lambda p: _choice(p, tok.encode_text(ALWAYS_A) + [RETURN]), [{"id": DEFAULT_BASE_MODEL}])
    monkeypatch.setattr(ev, "_load_tokenizer", lambda model_arg, rev, tmpl: (tok, model_arg, False))
    try:
        with pytest.raises(RuntimeError, match="max-eval-s"):
            ev.main(_base_vllm_argv(rows, tmp_path / "r.json", stub.url, "0"))
    finally:
        stub.close()
    assert stub.payloads == []


def test_max_eval_s_ends_slow_responses_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tok: _FakeTokenizer
) -> None:
    rows = tmp_path / "rows.jsonl"
    _write_rows(rows)

    def slow(p: dict[str, Any]) -> dict[str, Any]:
        # The client deliberately times out. Release the handler during teardown.
        stub.closing.wait(timeout=3.0)
        return _choice(p, tok.encode_text(ALWAYS_A) + [RETURN])

    stub = _StubVllm(slow, [{"id": DEFAULT_BASE_MODEL}])
    monkeypatch.setattr(ev, "_load_tokenizer", lambda model_arg, rev, tmpl: (tok, model_arg, False))
    out = tmp_path / "r.json"
    try:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="max-eval-s"):
            ev.main(_base_vllm_argv(rows, out, stub.url, "1"))
        took = time.monotonic() - t0  # the eval alone, before the stub's shutdown
    finally:
        stub.close()
    assert stub.payloads  # Exercise a pending request, not just the setup timeout.
    assert took < 1.8  # requests and retry pauses end at the 1 s deadline, not after the 3 s replies
    assert not out.exists()


def test_max_eval_s_counts_grading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tok: _FakeTokenizer) -> None:
    rows = tmp_path / "rows.jsonl"
    _write_rows(rows)
    stub = _StubVllm(lambda p: _choice(p, tok.encode_text(ALWAYS_A) + [RETURN]), [{"id": DEFAULT_BASE_MODEL}])
    monkeypatch.setattr(ev, "_load_tokenizer", lambda model_arg, rev, tmpl: (tok, model_arg, False))
    grade, now = ev._aggregate_items, [1000.0]

    class _EvalClock:
        """The eval module's clock only: generation takes no time on it, grading takes 61 s."""

        def __getattr__(self, name: str) -> Any:
            return getattr(time, name)

        def monotonic(self) -> float:
            return now[0]

        def perf_counter(self) -> float:
            return now[0]

    def slow_grade(*a: Any, **kw: Any) -> Any:
        now[0] = 1061.0
        return grade(*a, **kw)

    monkeypatch.setattr(ev, "_aggregate_items", slow_grade)
    monkeypatch.setattr(ev, "time", _EvalClock())
    out = tmp_path / "r.json"
    try:
        with pytest.raises(RuntimeError, match=r"took \d+ s, over --max-eval-s 60 s"):
            ev.main(_base_vllm_argv(rows, out, stub.url, "60"))
    finally:
        stub.close()
    assert len(stub.payloads) == 12  # generation finished in budget; grading pushed it over
    assert not out.exists()


def test_submission_gives_the_launch_line_and_the_manifest_eval_command_verbatim() -> None:
    root = Path(__file__).resolve().parents[2]
    # The short writeup names the server and links to its full launch command.
    page = (root / "competition" / "SUBMISSION.md").read_text()
    details = (root / "competition" / "SUBMISSION_DETAILS.md").read_text()
    cmd = yaml.safe_load((root / "competition" / "submission.yaml").read_text())["finetune"]["eval_command"]
    launch = serve_vllm.build_serve_command(
        "<adapter dir>", "datadoctor-<digest12>", host="0.0.0.0", port=8000, max_new_tokens=1024, extra=[]
    )
    for text in (page, details):
        assert f"\nARM=both {cmd}\n" in text
    assert "`serve_vllm`" in page and "`VLLM_SERVER_URL`" in page
    server = 'ADAPTER="$MODEL" PYTHONPATH=. python -B -m scripts.competition.ft_gpt_oss_datadoctor.serve_vllm'
    destination = '--adapter-dir "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/datadoctor_gptoss/served_adapter"'
    assert f"\n{server} --port 8000 \\\n  {destination}\n" in details
    assert "](SUBMISSION_DETAILS.md)" in page
    assert f"\n{shlex.join(launch)}\n" in details


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
