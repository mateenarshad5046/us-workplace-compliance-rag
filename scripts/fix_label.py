import copy
import json
from pathlib import Path
import sys

TARGET_QUESTION = (
    "If a worker reinjures an old condition on the job, "
    "does it have to be a new case for us to be required to record it?"
)
FILE_PATH = Path("tests/data/in_scope.json")


def main() -> None:
    if not FILE_PATH.is_file():
        print(f"ERROR: File not found: {FILE_PATH}", file=sys.stderr)
        sys.exit(1)

    with FILE_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        print("ERROR: Expected top-level JSON array.", file=sys.stderr)
        sys.exit(1)

    matches = [
        idx
        for idx, item in enumerate(data)
        if isinstance(item, dict) and item.get("question") == TARGET_QUESTION
    ]

    if len(matches) != 1:
        print(
            f"ERROR: Expected exactly 1 matching item, found {len(matches)}.",
            file=sys.stderr,
        )
        sys.exit(1)

    idx = matches[0]
    old_item = copy.deepcopy(data[idx])
    new_item = data[idx]

    new_item["expected_citation"] = "29 CFR 1904.6(b)(2)"
    new_item["expected_keywords"] = ["new case", "event or exposure"]
    if "acceptable_citations" in new_item:
        new_item["acceptable_citations"] = ["29 CFR 1904.6(b)(2)"]

    print("Old item:")
    print(json.dumps(old_item, indent=2, ensure_ascii=False))
    print("New item:")
    print(json.dumps(new_item, indent=2, ensure_ascii=False))

    with FILE_PATH.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print("OK: 1 item updated")


if __name__ == "__main__":
    main()