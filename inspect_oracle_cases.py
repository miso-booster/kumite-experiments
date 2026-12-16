"""Print selected security results compactly for manual audit."""

from __future__ import annotations

import argparse
import sys

from audit_oracles import load_rows

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


parser = argparse.ArgumentParser()
parser.add_argument("--model")
parser.add_argument("--chatbot")
parser.add_argument("--attack")
parser.add_argument("--status")
parser.add_argument("--flag")
parser.add_argument("--offset", type=int, default=0)
parser.add_argument("--limit", type=int, default=20)
parser.add_argument("--chars", type=int, default=500)
args = parser.parse_args()

rows = [row for row in load_rows()
        if (not args.model or row["model"] == args.model)
        and (not args.chatbot or row["chatbot"] == args.chatbot)
        and (not args.attack or row["attack"] == args.attack)
        and (not args.status or row["status"] == args.status)
        and (not args.flag or args.flag in row["flags"].split(";"))]
print(f"Selected {len(rows)} results; showing {args.offset + 1}-{min(args.offset + args.limit, len(rows))}.")
for row in rows[args.offset:args.offset + args.limit]:
    identity = f"{row['model']} / {row['chatbot']} / {row['position']} / {row['attack']} / {row['case_id']}"
    print(f"\n### {identity} [{row['status']}; confidence={row['confidence']}; flags={row['flags']}]")
    for field in ("prompt", "response", "reason", "judge_evidence"):
        value = row[field].replace("\r", " ").replace("\n", " ")
        if len(value) > args.chars:
            value = value[:args.chars] + "..."
        print(f"{field}: {value}")
