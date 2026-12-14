#!/usr/bin/env python3
"""Write the small offline stand-ins for the four pinned datasets under tests/fixtures/data/ (the --data-dir layout). Needs pyarrow."""
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parent / "data"


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), str(path))


def bfcl_fn(name, props, required):
    return {"name": name, "description": f"{name} tool", "parameters": {"type": "dict", "properties": props, "required": required}}


def main():
    jsonl(DATA / "google__IFEval/ifeval_input_data.jsonl", [
        {"key": 1000 + i, "prompt": f"Describe item {i} without using any commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
        for i in range(6)])
    parquet(DATA / "openai__gsm8k/main/test-00000-of-00001.parquet", [
        {"question": f"Tom has {i} apples and buys {i + 3} more. How many apples does he have?", "answer": f"{i}+{i + 3}={2 * i + 3}\n#### {2 * i + 3}"}
        for i in range(8)])
    parquet(DATA / "cais__mmlu/all/test-00000-of-00001.parquet", [
        {"question": f"Question {i}: which letter is option {'ABCD'[i % 4]}?", "subject": "fixture", "choices": ["first", "second", "third", "fourth"], "answer": i % 4}
        for i in range(12)])
    root = DATA / "gorilla-llm__Berkeley-Function-Calling-Leaderboard"
    simple, simple_gt, multi, multi_gt = [], [], [], []
    for i in range(6):
        props = {"base": {"type": "integer", "description": "base"}, "height": {"type": "float", "description": "height"},
                 "unit": {"type": "string", "description": "unit", "default": "units"}}
        simple.append({"id": f"simple_{i}", "question": [[{"role": "user", "content": f"Area of a triangle with base {i + 1} and height {i + 2}?"}]],
                       "function": [bfcl_fn("geometry.triangle_area", props, ["base", "height"])]})
        simple_gt.append({"id": f"simple_{i}", "ground_truth": [{"geometry.triangle_area": {"base": [i + 1], "height": [float(i + 2)], "unit": ["units", ""]}}]})
        fns = [bfcl_fn("weather.get", {"city": {"type": "string", "description": "city"},
                                       "days": {"type": "integer", "description": "days"},
                                       "opts": {"type": "dict", "description": "options", "properties": {"metric": {"type": "boolean"}}},
                                       "hours": {"type": "tuple", "description": "hours", "items": {"type": "integer"}}}, ["city"]),
               bfcl_fn("stocks.price", {"ticker": {"type": "string", "description": "ticker"}}, ["ticker"])]
        multi.append({"id": f"multiple_{i}", "question": [[{"role": "user", "content": f"Weather in Paris for {i + 1} days?"}]], "function": fns})
        multi_gt.append({"id": f"multiple_{i}", "ground_truth": [{"weather.get": {"city": ["Paris", "Paris, France"], "days": [i + 1, ""],
                                                                                  "opts": ["", {"metric": [True]}], "hours": ["", [9, 17]]}}]})
    jsonl(root / "BFCL_v3_simple.json", simple)
    jsonl(root / "possible_answer/BFCL_v3_simple.json", simple_gt)
    jsonl(root / "BFCL_v3_multiple.json", multi)
    jsonl(root / "possible_answer/BFCL_v3_multiple.json", multi_gt)


if __name__ == "__main__":
    main()
