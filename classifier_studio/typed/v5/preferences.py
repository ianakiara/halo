"""Operator-owned allowlists. Only stable catalog IDs cross the UI boundary."""

import hashlib
import json
import math
import os
from pathlib import Path
import re

import yaml
from runner.worker import PINS, check
from providers import DEEP, HY, Invalid, encode

ROOT = Path(__file__).resolve().parent
WRITER_LIMIT = 4
JUDGE_LIMIT = 3
CATALOG = ROOT / "openrouter.json"
DEFAULT_FILE = ROOT / "models.yaml"


def allowed(value, options, name):
    check(
        isinstance(value, list)
        and value
        and all(isinstance(x, str) and x in options for x in value)
        and len(set(value)) == len(value),
        "Check the " + name + " list in the Studio profile.",
    )
    return value


def reserve(m):
    # Round up for a single call. Charge no reserve for strictly zero-price routes.
    if m["tier"] == "Free":
        return 0
    return max(2, math.ceil((40000 * m["prompt"] + 4100 * m["completion"]) / 10000))


class Profile:
    def __init__(self, path=None):
        path = Path(
            path or os.environ.get("HALO_STUDIO_MODELS") or DEFAULT_FILE
        ).expanduser()
        try:
            cfg = yaml.safe_load(path.read_text())
        except (OSError, yaml.YAMLError):
            raise ValueError(
                "Cannot load the Studio model profile. Check the path and YAML."
            ) from None
        # Continue to accept personal 5.1 profiles without rewriting the file.
        if isinstance(cfg, dict) and "writer" in cfg and "writers" not in cfg:
            cfg["writers"] = [cfg.pop("writer")]
        check(
            isinstance(cfg, dict)
            and set(cfg) == {"profile", "openrouter", "halo", "writers", "judges"},
            "Expected profile, openrouter, writers, judges and halo.",
        )
        name = cfg["profile"]
        check(
            isinstance(name, str) and re.fullmatch(r"[\w .-]{1,40}", name),
            "Give the environment a short name.",
        )
        catalog = json.loads(CATALOG.read_text())
        pool = {
            m["id"]: dict(m, family=m["id"].split("/")[0], cents=reserve(m))
            for m in catalog["models"]
        }
        ids = (
            list(pool)
            if cfg["openrouter"] == "all"
            else allowed(cfg["openrouter"], pool, "OpenRouter")
        )
        self.models = {k: pool[k] for k in ids}
        self.targets = allowed(cfg["halo"], PINS, "Halo")
        defaults = dict(writers=cfg["writers"], judges=cfg["judges"])
        self.validate(defaults)
        document = dict(
            name=name,
            defaults=defaults,
            models=list(self.models.values()),
            asOf=catalog["asOf"],
            halo=[dict(id=k, revision=PINS[k]) for k in self.targets],
        )
        # Preserve the environment key for equivalent 5.1 preferences, including
        # the user's separate Halo target. Never reuse it for a different team.
        identity = document
        if len(defaults["writers"]) == 1 and len(defaults["judges"]) == 2:
            first, second = defaults["judges"]
            identity = dict(
                document,
                defaults=dict(
                    writer=defaults["writers"][0], reader=first, secondReader=second
                ),
            )
        self.key = hashlib.sha256(encode(identity).encode()).hexdigest()[:20]
        self.public = dict(document, key=self.key)
        self.policy = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def validate(self, opts):
        writers, judges = opts.get("writers"), opts.get("judges")
        check(
            isinstance(writers, list) and 1 <= len(writers) <= WRITER_LIMIT,
            "Choose 1 to 4 writers.",
        )
        check(
            isinstance(judges, list) and 1 <= len(judges) <= JUDGE_LIMIT,
            "Choose 1 to 3 judges.",
        )
        check(
            all(isinstance(v, str) and v in self.models for v in writers + judges),
            "Choose models from this environment.",
        )
        families = {self.models[v]["family"] for v in judges}
        check(
            len(families) == len(judges)
            and all(self.models[v]["family"] not in families for v in writers),
            "Each judge must come from a different family than the writers and other judges.",
        )

    def check_settings(self, opts):
        check(
            opts.get("profile") == self.key,
            "Model settings changed. Reload Studio before starting.",
        )
        self.validate(opts)

        check(
            type(opts.get("rows")) is int and opts["rows"] >= 2 * len(opts["writers"]),
            "Give each writer at least one pair of examples.",
        )

    @staticmethod
    def assignments(opts, items):
        # Assignment follows the original pair, even if a retry has fewer cases.
        groups = {}
        for item in items:
            seat = item["index"] % len(opts["writers"])
            groups.setdefault(seat, []).append(item)
        return groups.items()

    def estimate(self, opts, items=None):
        self.check_settings(opts)
        # A wave has up to three pairs. One request per active writer slot,
        # then each judge reads one side at a time, blind to the other.
        if items is None:
            pairs = opts["rows"] // 2
            waves = [
                [dict(index=i) for i in range(start, min(start + 3, pairs))]
                for start in range(0, pairs, 3)
            ]
            passes = opts["passes"]
        else:
            waves, passes = [items], 1
        routes = []
        for wave in waves:
            routes.extend(
                opts["writers"][seat] for seat, _ in self.assignments(opts, wave)
            )
            routes.extend(opts["judges"] * 2)
        return dict(
            chat=len(routes) * passes,
            usd=sum(self.models[m]["cents"] for m in routes) * passes / 100,
        )

    def compose(self, builder, items, model, *rest):
        # The frozen prompt builder uses legacy IDs as templates. Select the real
        # route before the request is priced, hashed, recorded or sent.
        req = builder(items, DEEP if rest else HY, *rest)
        route = self.models[model]
        req["model"] = model
        req["provider"]["max_price"] = {k: route[k] for k in ("prompt", "completion")}
        if route["format"] == "json_object":
            schema = req["response_format"]["json_schema"]["schema"]
            req["messages"][0]["content"] += (
                "\nReturn exactly this JSON schema's fields.\n" + encode(schema)
            )
            req["response_format"] = {"type": "json_object"}
        check(
            len(req["messages"][0]["content"].encode()) < 36000,
            "This request is too long.",
        )
        return req

    def reservation(self, current, req, action, group):
        opts = current["settings"]
        self.check_settings(opts)
        if action == "writer":
            ids = opts["writers"]
            index = group.rsplit("-", 1)[-1]
        else:
            check(action == "reviewer" and group.count("-") >= 2, "Invalid reviewer.")
            ids = opts["judges"]
            index = group.rsplit("-", 2)[1]
        check(
            index in map(str, range(len(ids))) and ids[int(index)] == req["model"],
            "Unexpected model for this role.",
        )
        route = self.models[req["model"]]
        check(
            req["reasoning"] == {"enabled": False}
            and req["provider"]
            == {
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {k: route[k] for k in ("prompt", "completion")},
            },
            "Provider settings changed.",
        )
        return route["cents"] / 100

    @staticmethod
    def validate_reply(request, response):
        if request["response_format"]["type"] == "json_object":
            # Gemma offers JSON mode. Enforce the same local schema as the other routes.
            from jsonschema import Draft202012Validator

            schema = json.loads(request["messages"][0]["content"].rsplit("\n", 1)[1])
            if not Draft202012Validator(schema).is_valid(response):
                raise Invalid("The model returned the wrong fields.")
