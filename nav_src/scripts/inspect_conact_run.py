#!/usr/bin/env python
"""Inspect ConAct-style NavGPT detailed logs without calling any API."""
import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List


def extract_block(text: str, tag: str) -> str:
    match = re.search(
        rf"<{tag}\s*>(.*?)</{tag}>",
        text or "",
        flags=re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


def parse_json_or_text(text: str) -> Any:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    if not text:
        return ""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def extract_action_input(text: str) -> str:
    match = re.search(
        r"Action\s*\d*\s*Input\s*\d*\s*:[\s]*\"?([a-fA-F0-9]{32})\"?",
        text or "",
        flags=re.DOTALL,
    )
    return match.group(1) if match else ""


def memory_from_tool_call(tool_call: Any) -> str:
    if not isinstance(tool_call, dict):
        return ""
    context_action = tool_call.get("context_action")
    if context_action is None and str(tool_call.get("name", "")).startswith("memory_"):
        context_action = tool_call
    if not isinstance(context_action, dict):
        return ""
    arguments = context_action.get("arguments") or {}
    if not isinstance(arguments, dict):
        return ""
    value = (
        arguments.get("spatial_memory")
        or arguments.get("memory")
        or arguments.get("memory_patch")
        or arguments.get("patch")
    )
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=True)


def records_from_llm_thoughts(thoughts: List[str]) -> List[Dict[str, Any]]:
    records = []
    for idx, thought in enumerate(thoughts or []):
        folding = parse_json_or_text(extract_block(thought, "folding"))
        tool_call = parse_json_or_text(extract_block(thought, "tool_call"))
        summary = ""
        if isinstance(folding, dict):
            summary = folding.get("summary") or folding.get("route_history") or ""
        elif isinstance(folding, str):
            summary = folding
        records.append({
            "step": idx + 1,
            "action_input": extract_action_input(thought),
            "context_action": parse_json_or_text(extract_block(thought, "context_action")),
            "folding_summary": summary,
            "spatial_memory": memory_from_tool_call(tool_call),
            "action_intent": extract_block(thought, "action_intent"),
            "navigation_observation": extract_block(thought, "navigation_observation"),
        })
    return records


def print_episode(item: Dict[str, Any]) -> None:
    instr_id = item.get("instr_id", "<unknown>")
    trajectory = item.get("trajectory") or item.get("path") or []
    print(f"\n=== {instr_id} ===")
    print(f"trajectory_len: {len(trajectory)}")
    print("trajectory:")
    for idx, node in enumerate(trajectory):
        vp = node[0] if isinstance(node, list) and node else node
        print(f"  {idx:02d}: {vp}")

    records = item.get("conact_records") or records_from_llm_thoughts(
        item.get("llm_thought") or []
    )
    print(f"conact_steps: {len(records)}")
    for record in records:
        step = record.get("step", "?")
        record_type = record.get("record_type") or "step"
        action_input = (
            record.get("executed_input")
            or record.get("action_input")
            or record.get("tool")
            or record.get("op")
            or ""
        )
        summary = record.get("folding_summary")
        if summary is None:
            folding = record.get("folding")
            summary = folding.get("summary", "") if isinstance(folding, dict) else folding
        if not summary:
            summary = record.get("folding_update") or ""
        memory = record.get("spatial_memory")
        if not memory:
            memory = memory_from_tool_call(record.get("tool_call"))
        context_action = record.get("context_action") or record.get("parsed_input")
        intent = record.get("action_intent") or ""
        print(f"  step {step}: {record_type} action={action_input}")
        if context_action:
            print(f"    context: {json.dumps(context_action, ensure_ascii=True)}")
        if summary:
            print(f"    fold: {summary}")
        if memory:
            print(f"    memory: {memory}")
        if intent:
            print(f"    intent: {intent}")
        reason = record.get("reason")
        if reason:
            print(f"    reason: {reason}")
        observation = record.get("observation")
        if record_type == "parser_error" and observation:
            print(f"    parser_observation: {observation}")

    state = item.get("conact_state")
    if state:
        print("final_conact_state:")
        for key, value in state.items():
            print(f"  {key}: {value}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("detail_json", type=Path)
    args = parser.parse_args()

    with args.detail_json.open() as f:
        data = json.load(f)
    for item in data:
        print_episode(item)


if __name__ == "__main__":
    main()
