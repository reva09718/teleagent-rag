"""Summarize independent, per-answer judgments for a specific saved run."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from .paired import latency, read_cases


def summarize(rows, grades):
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows) or len(grades) != len(rows) or set(by_id) != {g["id"] for g in grades}:
        raise ValueError("Provide one grade per answer")
    correct = cited = supported = both = 0
    for grade in grades:
        row = by_id[grade["id"]]
        if grade["answer_hash"] != answer_hash(row):
            raise ValueError(f"Grade for a different response at {row['id']}")
        if any(grade[k] not in {"0", "1"} for k in ("correct", "supported")) or not grade["reason"]:
            raise ValueError(f"Incomplete grade at {row['id']}")
        references = re.findall(r"\[Source\s*(\d+)\]", row["answer"], re.I)
        valid = bool(references) and all(1 <= int(n) <= len(row["sources"]) for n in references)
        if grade["supported"] == "1" and not valid:
            raise ValueError(f"No valid citation at {row['id']}")
        correct += int(grade["correct"])
        cited += valid
        supported += int(grade["supported"])
        both += grade["correct"] == grade["supported"] == "1"
    return {"n": len(rows), "correct": correct, "valid_citation": cited,
            "supported": supported, "both": both, **latency(rows, "latency_s")}


def answer_hash(row):
    payload = json.dumps([row["answer"], row["sources"]], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("grades", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.report.read_text(encoding="utf-8"))["results"]
    if sorted(r["id"] for r in rows) != sorted(c["id"] for c in read_cases("short_answers.csv")):
        raise ValueError("Expected the complete short-answer set")
    if not args.grades.exists():
        with args.grades.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["id", "answer_hash", "correct", "supported", "reason"])
            for row in rows:
                writer.writerow([row["id"], answer_hash(row), "", "", ""])
        print("Fill in both binary grades and a reason for each answer, then rerun.")
        return
    with args.grades.open(encoding="utf-8", newline="") as f:
        print(json.dumps(summarize(rows, list(csv.DictReader(f))), indent=2))


if __name__ == "__main__":
    main()
