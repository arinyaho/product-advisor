"""Count the model calls of an audience graph built from scratch, without and with the unified graph's store as `seed_store`.

A synthetic corpus of fake Slack records is built into a unified graph, then a subset of it into an audience graph twice:
once without `seed_store` and once with the unified graph's `extraction-responses.json`. A counting fake model and
embedder stand in for every endpoint, so no request leaves the process. Run from the repository root:

    PYTHONPATH=. python eval/seed_store_calls.py [--records 24] [--audience 12]
"""
import argparse
import asyncio
import json
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from company_context import private_slack_graph as graph

MARKER = re.compile(r"\b[A-Z]+MARK\b")
SETTINGS = {"chat_url": "http://fake:11434/v1", "embedding_url": "http://fake:11434/v1", "chat_model": "chat",
            "embedding_model": "embed", "dimensions": 1024}


class CountingModels:
    """Extract a shared entity whose long descriptions carry each record's marker, so merges also ask for summaries."""
    config = {"chat_model": "synthetic", "embedding_model": "synthetic", "dimensions": 4}
    active_calls = frozenset()
    cut_off_replies = 0
    failed = False
    counts = {}

    def __init__(self, *args, **kwargs):
        self.calls = 0

    async def embed(self, texts):
        self.calls += 1
        self.counts["embedding calls"] += 1
        self.counts["embedded texts"] += len(texts)
        return np.asarray([[1., .1, .1, .1] for _ in texts], dtype=np.float32)

    async def extract(self, prompt, *args, **kwargs):
        self.calls += 1
        markers = sorted(set(MARKER.findall(prompt)))
        if '{"Description"' in prompt:
            self.counts["other model calls"] += 1
            return "Summary of " + " ".join(markers)
        self.counts["extraction calls"] += 1
        filler = " detail" * 700
        lines = []
        for marker in markers:
            lines += [f"entity<|#|>Shared Vendor<|#|>Organization<|#|>Vendor note {marker}{filler}",
                      f"entity<|#|>Topic {marker}<|#|>Concept<|#|>Topic about {marker}",
                      f"relation<|#|>Shared Vendor<|#|>Topic {marker}<|#|>discussion<|#|>Vendor discussed {marker}"]
        return "\n".join(lines + ["<|COMPLETE|>"])


def fake_record(number):
    marker = "".join(chr(ord("A") + int(digit)) for digit in f"{number:03d}") + "MARK"
    return {"source_id": f"slack:{number}", "source_type": "slack", "url": f"https://example.slack.com/archives/C123/p{number}",
            "title": "Synthetic", "text": f"Vendor update {marker}", "person_id": None, "author": None,
            "record_kind": "source", "collected_at": "2026-01-01T00:00:00+00:00", "updated_at": None, "occurred_at": None,
            "slack_conversation": {"id": "C123", "is_im": False, "is_mpim": False, "is_private": False}}


def build(directory, records, profile, **fields):
    """Build `records` from scratch as the first generation of the graph in `directory`; return the calls it made."""
    directory.mkdir(mode=0o700)
    root = directory / "generation-1"
    root.mkdir(mode=0o700)
    CountingModels.counts = dict.fromkeys(("extraction calls", "other model calls", "embedding calls", "embedded texts"), 0)
    request = {"revision": "a" * 64, "build": "build-a", "records": records, "read_claims": False, **fields}
    with patch.object(graph, "ConfiguredModels", CountingModels):
        asyncio.run(graph.build_batch(root, request, profile=profile))
    return CountingModels.counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=24)
    parser.add_argument("--audience", type=int, default=12)
    args = parser.parse_args()
    records = [fake_record(number) for number in range(1, args.records + 1)]
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        settings = base / "settings"
        settings.mkdir(mode=0o700)
        graph.private_textbooks.write(settings / "settings.json", SETTINGS)
        profile = graph.configured_profile(settings)
        results = {"unified": build(base / "unified", records, profile)}
        subset = records[::args.records // args.audience][:args.audience]
        results["audience without seed_store"] = build(base / "audience-1", subset, profile)
        results["audience with seed_store"] = build(base / "audience-2", subset, profile,
                                                    seed_store=str(base / "unified" / graph.RESPONSE_STORE))
    print(json.dumps({"records": args.records, "audience_records": len(subset), "builds": results}, indent=2))


if __name__ == "__main__":
    main()
