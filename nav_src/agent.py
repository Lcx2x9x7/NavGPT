"""Agent that interacts with Matterport3D simulator via a hierarchical planning approach."""
import copy
import json
import os
import openai
import requests
import yaml
import re
import warnings
import numpy as np
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple, Dict, Union

from env import R2RNavBatch
from argparse import Namespace
from agent_base import BaseAgent

from langchain import HuggingFacePipeline
from langchain.agents.agent import AgentExecutor, AgentAction, AgentOutputParser
from langchain.agents.mrkl.base import ZeroShotAgent
from langchain.agents.tools import Tool
from langchain.chains import LLMChain
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.schema import (
    AgentAction,
    AgentFinish,
    BaseMessage,
    BaseOutputParser,
    OutputParserException
)
from langchain.base_language import BaseLanguageModel

from langchain.agents.mrkl.prompt import FORMAT_INSTRUCTIONS
from prompt.planner_prompt import (
    ACTION_PROMPT,
    HISTORY_PROMPT,
    PLANNER_PROMPT,
    BACK_TRACE_PROMPT,
    MAKE_ACTION_TOOL_NAME,
    MAKE_ACTION_TOOL_DESCRIPTION,
    MEMORY_UPDATE_TOOL_NAME,
    MEMORY_UPDATE_TOOL_DESCRIPTION,
    TOPO_CONTEXT_ACTION_DESCRIPTION,
    BACK_TRACE_TOOL_NAME,
    BACK_TRACE_TOOL_DESCRIPTION,
    VLN_ORCHESTRATOR_PROMPT,
    VLN_GPT4_PROMPT,
    VLN_GPT35_PROMPT,
    VLN_CONACT_PROMPT,
    VLN_TOPO_CONACT_PROMPT,
)

FINAL_ANSWER_ACTION = "Final Answer:"
EXCEPTION_TOOL_NAME = "_Exception"
MAX_SCRATCHPAD_LENGTH = 7000
CONACT_RAW_TRACE_LENGTH = 3500
CONACT_MAX_MEMORY_LINES = 8

MISSING_ACTION_AFTER_THOUGHT_ERROR_MESSAGE = (
    "Invalid Format: Missing 'Action:' after 'Thought:"
)
MISSING_ACTION_INPUT_AFTER_ACTION_ERROR_MESSAGE = (
    "Invalid Format: Missing 'Action Input:' after 'Action:'"
)
FINAL_ANSWER_AND_PARSABLE_ACTION_ERROR_MESSAGE = (
    "Parsing LLM output produced both a final answer and a parse-able action:"
)


def _extract_xml_block(text: str, tag: str) -> str:
    pattern = rf"<{tag}\s*>(.*?)</{tag}>"
    match = re.search(pattern, text or "", re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def _strip_code_fence(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _load_json_or_text(text: str) -> Union[Dict[str, Any], List[Any], str]:
    text = _strip_code_fence(text)
    if not text:
        return ""
    value: Union[Dict[str, Any], List[Any], str] = text
    for _ in range(2):
        if not isinstance(value, str):
            return value
        candidate = _strip_code_fence(value)
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            return candidate
    return value


def _json_or_text_to_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=True)


def _append_compact_line(existing: str, update: str, max_lines: int = CONACT_MAX_MEMORY_LINES) -> str:
    update = (update or "").strip()
    if not update or update.lower() in {"none", "n/a", "null"}:
        return existing
    lines = [
        line.strip().lstrip("- ").strip()
        for line in (existing or "").splitlines()
        if line.strip() and line.strip().lower() != "none yet."
    ]
    lines.append(update.lstrip("- ").strip())
    deduped = []
    for line in lines:
        if not deduped or deduped[-1] != line:
            deduped.append(line)
    return "\n".join(f"- {line}" for line in deduped[-max_lines:])


def _as_list(value: Any) -> List[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    return [value]


def _merge_unique(existing: Any, update: Any, max_items: Optional[int] = None) -> List[Any]:
    merged: List[Any] = []
    for item in _as_list(existing) + _as_list(update):
        if item in (None, "", [], {}):
            continue
        if item not in merged:
            merged.append(item)
    if max_items is not None:
        return merged[-max_items:]
    return merged


def _extract_topo_context_action(text: str) -> Union[Dict[str, Any], str]:
    raw = _extract_xml_block(text, "context_action")
    parsed = _load_json_or_text(raw)
    if isinstance(parsed, dict):
        return parsed
    return raw or ""


class NavGPTOutputParser(AgentOutputParser):
    """MRKL Output parser for the chat agent."""

    def get_format_instructions(self) -> str:
        return FORMAT_INSTRUCTIONS

    def parse(self, text: str) -> Union[AgentAction, AgentFinish]:
        includes_answer = FINAL_ANSWER_ACTION in text
        regex = r"Action\s*\d*\s*:[\s]*(.*?)\s*Action\s*\d*\s*Input\s*\d*\s*:[\s]*(.*)"
        action_match = re.search(regex, text, re.DOTALL)
        if action_match:
            if includes_answer:
                raise OutputParserException(
                    f"{FINAL_ANSWER_AND_PARSABLE_ACTION_ERROR_MESSAGE}: {text}"
                )
            action = action_match.group(1).strip()
            action_input = action_match.group(2).strip()
            if action == MAKE_ACTION_TOOL_NAME:
                viewpoint_match = re.search(r"[a-fA-F0-9]{32}", action_input)
                if not viewpoint_match:
                    raise OutputParserException(
                        f"Could not parse action_maker viewpoint ID: `{text}`",
                        observation=(
                            "Invalid Format: action_maker requires a 32-character "
                            "viewpoint ID in Action Input."
                        ),
                        llm_output=text,
                        send_to_llm=True,
                    )
                tool_input = viewpoint_match.group(0)
                topo_context_action = _extract_topo_context_action(text)
                if topo_context_action:
                    tool_input = json.dumps({
                        "viewpoint_id": tool_input,
                        "context_action": topo_context_action,
                    }, ensure_ascii=True)
            else:
                tool_input = action_input.strip(" ").strip("'")
                if tool_input.startswith("SELECT ") is False:
                    tool_input = tool_input.strip('"')

            return AgentAction(action, tool_input, text)

        elif includes_answer:
            return AgentFinish(
                {"output": text.split(FINAL_ANSWER_ACTION)[-1].strip()}, text
            )

        if not re.search(r"Action\s*\d*\s*:[\s]*(.*?)", text, re.DOTALL):
            raise OutputParserException(
                f"Could not parse LLM output: `{text}`",
                observation=MISSING_ACTION_AFTER_THOUGHT_ERROR_MESSAGE,
                llm_output=text,
                send_to_llm=True,
            )
        elif not re.search(
            r"[\s]*Action\s*\d*\s*Input\s*\d*\s*:[\s]*(.*)", text, re.DOTALL
        ):
            raise OutputParserException(
                f"Could not parse LLM output: `{text}`",
                observation=MISSING_ACTION_INPUT_AFTER_ACTION_ERROR_MESSAGE,
                llm_output=text,
                send_to_llm=True,
            )
        else:
            raise OutputParserException(f"Could not parse LLM output: `{text}`")

    @property
    def _type(self) -> str:
        return "mrkl-NavGPT"

class VLNAgent(ZeroShotAgent):

    history: Optional[List[str]] = None 
    use_conact: bool = False
    folded_route_history: str = ""
    spatial_memory: str = ""
    recent_step_record: str = ""
    conact_records: Optional[List[Dict[str, Any]]] = None
    conact_synced_steps: int = 0
    conact_memory_ready: bool = False
    conact_memory_updates: int = 0
    conact_max_memory_updates: int = 4
    use_topo_conact: bool = False
    topo_memory: Optional[Dict[str, Any]] = None
    topo_context_records: Optional[List[Dict[str, Any]]] = None

    def reset_conact_state(self) -> None:
        self.folded_route_history = ""
        self.spatial_memory = ""
        self.recent_step_record = ""
        self.conact_records = []
        self.conact_synced_steps = 0
        self.conact_memory_ready = False
        self.conact_memory_updates = 0

    def reset_topo_conact_state(self) -> None:
        self.reset_conact_state()
        self.topo_memory = {
            "route_history": [],
            "nodes": {},
            "beliefs": {
                "goal_clues": [],
                "bad_choices": [],
            },
        }
        self.topo_context_records = []

    def _ensure_topo_memory(self) -> Dict[str, Any]:
        if not isinstance(self.topo_memory, dict):
            self.reset_topo_conact_state()
        assert isinstance(self.topo_memory, dict)
        self.topo_memory.setdefault("route_history", [])
        self.topo_memory.setdefault("nodes", {})
        self.topo_memory.setdefault("beliefs", {})
        self.topo_memory["beliefs"].setdefault("goal_clues", [])
        self.topo_memory["beliefs"].setdefault("bad_choices", [])
        return self.topo_memory

    def _format_topo_conact_state(self, raw_trace: str) -> str:
        topo_memory = self._ensure_topo_memory()
        recent_record = self.recent_step_record or "None yet."
        raw_trace = raw_trace or "No previous raw trace yet."
        return (
            "\n[Topo-ConAct Structured State]\n"
            "Topological Working Memory:\n"
            f"{json.dumps(topo_memory, ensure_ascii=True, indent=2)}\n\n"
            "Recent Step Record:\n"
            f"{recent_record}\n\n"
            "Recent Raw Trace:\n"
            f"{raw_trace}\n"
        )

    def apply_topo_context_action(
        self,
        context_action: Union[Dict[str, Any], str],
        current_viewpoint: str = "",
        visible_candidates: Optional[Sequence[str]] = None,
        source: str = "model_output",
    ) -> None:
        topo_memory = self._ensure_topo_memory()
        parsed = context_action
        if not isinstance(parsed, dict):
            parsed = _load_json_or_text(str(context_action or ""))
        if not isinstance(parsed, dict):
            parsed = {"op": "noop", "raw": str(context_action or "")}

        op = str(parsed.get("op") or "noop").strip().lower()
        if op not in {"add", "update", "delete", "noop"}:
            op = "noop"

        nodes = topo_memory.setdefault("nodes", {})
        beliefs = topo_memory.setdefault("beliefs", {})
        beliefs.setdefault("goal_clues", [])
        beliefs.setdefault("bad_choices", [])

        record: Dict[str, Any] = {
            "record_type": "topo_context_action",
            "source": source,
            "op": op,
            "current_viewpoint": current_viewpoint,
            "visible_candidates": list(visible_candidates or []),
            "parsed_input": parsed,
        }

        if op == "delete":
            for node_id in _as_list(
                parsed.get("node_ids") or parsed.get("viewpoint_ids") or parsed.get("viewpoint_id")
            ):
                if isinstance(node_id, str) and node_id in nodes:
                    nodes.pop(node_id, None)
            belief_patch = parsed.get("beliefs") or {}
            if isinstance(belief_patch, dict):
                for key in ("goal_clues", "bad_choices"):
                    remove_items = set(_as_list(belief_patch.get(key)))
                    beliefs[key] = [item for item in beliefs.get(key, []) if item not in remove_items]
        elif op in {"add", "update"}:
            node_patch = parsed.get("node") or parsed.get("node_patch") or {}
            if not isinstance(node_patch, dict):
                node_patch = {}
            viewpoint_id = (
                parsed.get("viewpoint_id")
                or node_patch.get("viewpoint_id")
                or current_viewpoint
            )
            if viewpoint_id:
                node = nodes.setdefault(str(viewpoint_id), {})
                node["visited"] = bool(node.get("visited") or viewpoint_id == current_viewpoint)
                for key in ("landmarks", "objects", "room_clues"):
                    if key in parsed or key in node_patch:
                        node[key] = _merge_unique(
                            node.get(key, []),
                            parsed.get(key) or node_patch.get(key),
                            max_items=8,
                        )
                if parsed.get("instruction_progress") or node_patch.get("instruction_progress"):
                    node["instruction_progress"] = (
                        parsed.get("instruction_progress")
                        or node_patch.get("instruction_progress")
                    )
                if parsed.get("status") or node_patch.get("status"):
                    node["status"] = parsed.get("status") or node_patch.get("status")

                existing_edges = node.get("candidate_edges", [])
                if not isinstance(existing_edges, list):
                    existing_edges = []
                by_target = {
                    edge.get("to"): dict(edge)
                    for edge in existing_edges
                    if isinstance(edge, dict) and edge.get("to")
                }
                edge_updates = (
                    parsed.get("candidate_edges")
                    or node_patch.get("candidate_edges")
                    or parsed.get("edges")
                    or node_patch.get("edges")
                )
                for edge in _as_list(edge_updates):
                    if isinstance(edge, dict):
                        target = edge.get("to") or edge.get("viewpoint_id") or edge.get("target")
                        if not target:
                            continue
                        merged_edge = by_target.get(target, {})
                        merged_edge.update(edge)
                        merged_edge["to"] = target
                        by_target[target] = merged_edge
                    elif edge:
                        by_target[str(edge)] = {"to": str(edge)}
                node["candidate_edges"] = list(by_target.values())[-12:]

                reason = parsed.get("reason")
                if reason:
                    node["notes"] = _merge_unique(node.get("notes", []), reason, max_items=6)

            belief_patch = parsed.get("beliefs") or {}
            if isinstance(belief_patch, dict):
                for key in ("goal_clues", "bad_choices"):
                    beliefs[key] = _merge_unique(
                        beliefs.get(key, []),
                        belief_patch.get(key),
                        max_items=10,
                    )

        if op != "noop":
            self.conact_memory_updates += 1
        if self.topo_context_records is None:
            self.topo_context_records = []
        self.topo_context_records.append(record)
        if self.conact_records is None:
            self.conact_records = []
        self.conact_records.append(record)

    def record_topo_navigation(
        self,
        previous_viewpoint: str,
        next_viewpoint: str,
        turned_angle: str,
    ) -> None:
        topo_memory = self._ensure_topo_memory()
        route_history = topo_memory.setdefault("route_history", [])
        if previous_viewpoint and (not route_history or route_history[-1] != previous_viewpoint):
            route_history.append(previous_viewpoint)
        if next_viewpoint and (not route_history or route_history[-1] != next_viewpoint):
            route_history.append(next_viewpoint)

        nodes = topo_memory.setdefault("nodes", {})
        if previous_viewpoint:
            prev_node = nodes.setdefault(previous_viewpoint, {})
            prev_node["visited"] = True
            edges = prev_node.get("candidate_edges", [])
            if isinstance(edges, list):
                for edge in edges:
                    if isinstance(edge, dict) and edge.get("to") == next_viewpoint:
                        edge["status"] = "visited"
        if next_viewpoint:
            next_node = nodes.setdefault(next_viewpoint, {})
            next_node["visited"] = True

        self.recent_step_record = (
            f"Moved from {previous_viewpoint} to {next_viewpoint}. "
            f"Simulator action: {turned_angle}"
        )

    def _format_conact_state(self, raw_trace: str) -> str:
        route_history = self.folded_route_history or "None yet."
        spatial_memory = self.spatial_memory or "None yet."
        recent_record = self.recent_step_record or "None yet."
        memory_status = (
            "updated for the current observation"
            if self.conact_memory_ready
            else "not updated for the current observation"
        )
        memory_remaining = max(
            self.conact_max_memory_updates - self.conact_memory_updates, 0
        )
        raw_trace = raw_trace or "No previous raw trace yet."
        return (
            "\n[ConAct Structured State]\n"
            "Folded Route History:\n"
            f"{route_history}\n\n"
            "Spatial / Topological Memory:\n"
            f"{spatial_memory}\n\n"
            "Recent Step Record:\n"
            f"{recent_record}\n\n"
            "Memory Update Status:\n"
            f"{memory_status}\n\n"
            "Memory Update Budget:\n"
            f"{memory_remaining} remaining in this episode\n\n"
            "Recent Raw Trace:\n"
            f"{raw_trace}\n"
        )

    def _update_conact_state_from_output(
        self, step_idx: int, action: AgentAction, observation: str
    ) -> None:
        log = action.log or ""
        thinking = _extract_xml_block(log, "thinking")
        context_action = _extract_topo_context_action(log)
        folding_raw = _extract_xml_block(log, "folding")
        tool_call_raw = _extract_xml_block(log, "tool_call")
        nav_observation = _extract_xml_block(log, "navigation_observation")
        action_intent = _extract_xml_block(log, "action_intent")

        if self.use_topo_conact:
            recent_bits = [
                f"Step {step_idx + 1}",
                f"Executed: {action.tool}({action.tool_input})",
            ]
            if action_intent:
                recent_bits.append(f"Intent: {action_intent}")
            if nav_observation:
                recent_bits.append(f"LLM observation: {nav_observation}")
            self.recent_step_record = "\n".join(recent_bits)
            if self.conact_records is None:
                self.conact_records = []
            self.conact_records.append({
                "record_type": "topo_navigation_action",
                "step": step_idx + 1,
                "executed_tool": action.tool,
                "executed_input": action.tool_input,
                "thinking": thinking,
                "context_action": context_action,
                "navigation_observation": nav_observation,
                "action_intent": action_intent,
                "environment_observation": observation,
            })
            return

        folding = _load_json_or_text(folding_raw)
        tool_call = _load_json_or_text(tool_call_raw)

        if action.tool != MAKE_ACTION_TOOL_NAME:
            folding_summary = ""
            if isinstance(folding, dict):
                folding_summary = _json_or_text_to_str(
                    folding.get("summary") or folding.get("route_history")
                )
            elif isinstance(folding, str):
                folding_summary = folding
            self.folded_route_history = _append_compact_line(
                self.folded_route_history, folding_summary
            )

            memory_text = ""
            if isinstance(tool_call, dict):
                context_action = tool_call.get("context_action")
                if context_action is None and str(tool_call.get("name", "")).startswith("memory_"):
                    context_action = tool_call
                if isinstance(context_action, dict):
                    arguments = context_action.get("arguments") or {}
                    if isinstance(arguments, dict):
                        memory_text = _json_or_text_to_str(
                            arguments.get("spatial_memory")
                            or arguments.get("memory")
                            or arguments.get("memory_patch")
                            or arguments.get("patch")
                        )
            if memory_text:
                self.spatial_memory = memory_text

        recent_bits = [
            f"Step {step_idx + 1}",
            f"Executed: {action.tool}({action.tool_input})",
        ]
        if action_intent:
            recent_bits.append(f"Intent: {action_intent}")
        if nav_observation:
            recent_bits.append(f"LLM observation: {nav_observation}")
        self.recent_step_record = "\n".join(recent_bits)

        if self.conact_records is None:
            self.conact_records = []
        self.conact_records.append({
            "record_type": "navigation_action",
            "step": step_idx + 1,
            "executed_tool": action.tool,
            "executed_input": action.tool_input,
            "thinking": thinking,
            "folding": folding,
            "tool_call": tool_call,
            "navigation_observation": nav_observation,
            "action_intent": action_intent,
            "environment_observation": observation,
        })

    def _sync_conact_state(
        self, intermediate_steps: List[Tuple[AgentAction, str]]
    ) -> None:
        if not (self.use_conact or self.use_topo_conact):
            return
        if self.conact_records is None:
            self.conact_records = []
        for idx in range(self.conact_synced_steps, len(intermediate_steps)):
            action, observation = intermediate_steps[idx]
            if action.tool == MEMORY_UPDATE_TOOL_NAME:
                continue
            if action.tool == EXCEPTION_TOOL_NAME:
                self.conact_records.append({
                    "record_type": "parser_error",
                    "step": idx + 1,
                    "tool": action.tool,
                    "tool_input": action.tool_input,
                    "observation": observation,
                })
                continue
            self._update_conact_state_from_output(idx, action, observation)
        self.conact_synced_steps = len(intermediate_steps)

    def get_conact_state(self) -> Dict[str, Any]:
        if self.use_topo_conact:
            return {
                "mode": "topo_conact",
                "topo_memory": self._ensure_topo_memory(),
                "recent_step_record": self.recent_step_record,
                "context_updates": self.conact_memory_updates,
                "topo_context_records": self.topo_context_records or [],
            }
        return {
            "mode": "conact",
            "folded_route_history": self.folded_route_history,
            "spatial_memory": self.spatial_memory,
            "recent_step_record": self.recent_step_record,
            "memory_updates": self.conact_memory_updates,
            "max_memory_updates": self.conact_max_memory_updates,
            "memory_updates_remaining": max(
                self.conact_max_memory_updates - self.conact_memory_updates, 0
            ),
        }

    def _construct_scratchpad(
        self, intermediate_steps: List[Tuple[AgentAction, str]]
    ) -> Union[str, List[BaseMessage]]:
        """Construct the scratchpad that lets the agent continue its thought process."""
        self._sync_conact_state(intermediate_steps)
        thoughts = ""
        nav_step = 1
        for i, (action, observation) in enumerate(intermediate_steps):
            thoughts += action.log
            if (i == len(intermediate_steps) - 1) or (action.tool != MAKE_ACTION_TOOL_NAME):
                thoughts += f"\n{self.observation_prefix}{observation}\n{self.llm_prefix}"
            else:
                thoughts += f"\n{self.observation_prefix}{self.history[nav_step]}\n{self.llm_prefix}"
                nav_step += 1
        if self.use_topo_conact:
            return self._format_topo_conact_state(thoughts[-CONACT_RAW_TRACE_LENGTH:])
        if self.use_conact:
            return self._format_conact_state(thoughts[-CONACT_RAW_TRACE_LENGTH:])
        return thoughts

    def get_full_inputs(
        self, intermediate_steps: List[Tuple[AgentAction, str]], **kwargs: Any
    ) -> Dict[str, Any]:
        """Create the full inputs for the LLMChain from intermediate steps."""
        thoughts = self._construct_scratchpad(intermediate_steps)
        if not (self.use_conact or self.use_topo_conact):
            thoughts = thoughts[-MAX_SCRATCHPAD_LENGTH:]
        new_inputs = {"agent_scratchpad": thoughts, "stop": self._stop}
        if len(intermediate_steps) == 0:
            full_inputs = {**kwargs, **new_inputs}
        else:
            kwargs["init_observation"] = self.history[0]
            full_inputs = {**kwargs, **new_inputs}
        return full_inputs

class NavAgent(BaseAgent):
    def __init__(
            self, 
            env: R2RNavBatch, 
            config: Namespace):
        """
        Initialize the LLM Navigation Agent.

        Args:
            env: The Matterport3D environment.
            config: The configuration.
        """
        super().__init__(env)
        self.config = config

        if config.llm_model_name == 'llama-2-13b':
            from LLMs.Langchain_llama import Custom_Llama
            ckpt_dir = "LLMs/llama/llama-2-13b"
            tokenizer_path = "LLMs/llama/tokenizer.model"
            self.llm = Custom_Llama.from_model_id(
                temperature=config.temperature,
                ckpt_dir = ckpt_dir,
                tokenizer_path = tokenizer_path,
                max_seq_len = 8000,
                max_gen_len = 500,
                max_batch_size = 1,
            )
        else:
            _key = getattr(config, "api_key", None) or os.environ.get(
                "OPENAI_API_KEY"
            ) or os.environ.get("DASHSCOPE_API_KEY")
            _base = getattr(config, "api_base", None) or os.environ.get(
                "OPENAI_API_BASE"
            )
            _user_agent = getattr(config, "api_user_agent", None) or os.environ.get(
                "OPENAI_API_USER_AGENT"
            )
            if _user_agent:
                _session = requests.Session()
                _session.headers.update({
                    "Accept": "application/json",
                    "User-Agent": _user_agent,
                })
                openai.requestssession = _session
            _kw = {
                "temperature": config.temperature,
                "model_name": config.llm_model_name,
                "max_retries": 100,
            }
            if getattr(config, "disable_thinking", False):
                _kw["model_kwargs"] = {"enable_thinking": False}
            if _key:
                _kw["openai_api_key"] = _key
            if _base:
                _kw["openai_api_base"] = _base.rstrip("/")
            self.llm = ChatOpenAI(**_kw)
        # elif config.llm_model_name == 'Vicuna-v1.5-13b':
        #     from LLMs.Langchain_Vicuna import Custom_Vicuna
        #     self.llm = Custom_Vicuna.from_config(
        #         config = config,
        #     )
        # elif config.llm_model_name == 'FlanT5XXL':
        #     from LLMs.Langchain_FlanT5 import Custom_FlanT5
        #     self.llm = Custom_FlanT5.from_config(
        #         config = config,
        #     )
        # elif config.llm_model_name == 'Emu-14B':
        #     from LLMs.Langchain_Emu import Custom_Emu
        #     self.llm = Custom_Emu.from_config(
        #         config = config,
        #     )
        # else:
        #     from LLMs.Langchain_InstructBLIP import Custom_NavGPT_InstructBLIP
        #     self.llm = Custom_NavGPT.from_config(
        #         config = config,
        #     )

        self.output_parser = NavGPTOutputParser()
        self.agent_executor = self.create_vln_agent()

        plan_prompt = PromptTemplate(
            template=PLANNER_PROMPT,
            input_variables=["instruction"],
        )
        self.plan_chain = LLMChain(llm=self.llm, prompt=plan_prompt)
    
    def parse_action(self, llm_output: str) -> Tuple[str, str]:
        regex = r"(.*?)Final Answer:[\s]*(.*)"
        match = re.search(regex, llm_output, re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse LLM output: `{llm_output}`")

        thought = match.group(1).strip()
        action = match.group(2).strip(" ").strip('"').strip("'")

        return thought, action

    def get_his_viewpoints(self) -> str:
        '''Return the history of visited viewpoints for back tracing.'''
        his_viewpoints = ''
        # The last vp is not included in the history
        for i, detail in enumerate(self.traj[0]['details'][:-1]):
            viewpointID = detail['viewpointID']
            viewpoint_ob = detail['feature']
            his_viewpoints += f"Step {i+1}. Viewpoint ID '{viewpointID}':\n {viewpoint_ob}\n\n"
        return his_viewpoints
    
    def get_history(self, obs: dict, angle: str) -> str:
        '''Return the history of actions taken.'''
        history = f'{angle}\nCurrent viewpoint "{obs["viewpoint"]}": Scene from the viewpoint is a {obs["obs_summary"]}'
        return history

    def get_navigable_str(self, cur_heading: float, cur_elevation: float, navigable: dict) -> str:
        '''Return the navigable viewpoints as a string.'''
        navigable_str = ''

        for vp, items in navigable.items():
            heading = np.rad2deg(items['heading'])
            elevation = np.rad2deg(items['elevation'])
            distance = items['distance']
            rel_heading = heading - cur_heading
            rel_elevation = elevation - cur_elevation

            if self.config.use_relative_angle:
                navigable_str += f"'{vp}':\nheading: {rel_heading:.2f}, elevation: {rel_elevation:.2f}, distance: {distance:.2f}\n"
            else:
                navigable_str += f"'{vp}':\nheading: {heading:.2f}, elevation: {elevation:.2f}, distance: {distance:.2f}\n"

        return navigable_str

    def modify_heading_angles(self, heading_angle, observation_list, candidate_dict, object_list):
        # Function to normalize an angle to the range of -180 to 180
        def normalize_angle(angle):
            while angle > 180:
                angle -= 360
            while angle <= -180:
                angle += 360
            return angle
        
        def angle_to_left_right(angle):
            return f"left {-angle:.2f}" if angle < 0 else f"right {angle:.2f}"
        
        # Define the directions
        directions = ['Front', 'Front Right', 'Right', 'Rear Right', 'Rear', 'Rear Left', 'Left', 'Front Left']

        # Calculate the range of heading angles belonging to each direction
        range_idx = int((heading_angle - 22.5) // 45) + 1
        obs_idx = [(i + range_idx) % 8 for i in range(8)]
        
        # Initialize a dictionary to store the candidate viewpoints for each direction
        candidate_range = {}
        if not self.config.use_navigable:
            for viewpoint_id, viewpoint_data in candidate_dict.items():
                viewpoint_heading = np.rad2deg(viewpoint_data['heading'])
                vp_range_idx = int((viewpoint_heading - 22.5) // 45) + 1
                rel_viewpoint_heading = viewpoint_heading - heading_angle
                rel_viewpoint_heading = normalize_angle(rel_viewpoint_heading)
                rel_viewpoint_heading = angle_to_left_right(rel_viewpoint_heading)
                vp_description = rel_viewpoint_heading + f', {viewpoint_data["distance"]:.2f}m'
                # rel_range_idx = (vp_range_idx - range_idx) % 8
                candidate_range.setdefault(vp_range_idx, {}).update({viewpoint_id: vp_description})

        # Calculate the relative angle ranges based on the heading angle
        angle_ranges = [(angle - 22.5 - heading_angle, angle + 22.5 - heading_angle) for angle in range(0, 360, 45)]
        
        # Initialize an empty list to store the formatted strings
        formatted_strings = []
        
        # Iterate through the directions, angle ranges, and observation strings
        for direction, idx in zip(directions, obs_idx):
            # Calculate the relative angles and normalize them
            rel_angle1 = normalize_angle(angle_ranges[idx][0])
            rel_angle2 = normalize_angle(angle_ranges[idx][1])

            # Convert the angles to "left n" or "right n"
            left_right1 = angle_to_left_right(rel_angle1)
            left_right2 = angle_to_left_right(rel_angle2)
            
            # Create the formatted string
            formatted_string = f"{direction}, range ({left_right1} to {left_right2}): \n'{observation_list[idx]}'"

            # Add the objects to the formatted string
            object_dict = {}
            if len(object_list[idx]) > 0:
                object = object_list[idx]
                for obj, obj_data in object.items():
                    rel_obj_heading = obj_data['heading'] - heading_angle
                    rel_obj_heading = normalize_angle(rel_obj_heading)
                    rel_obj_heading = angle_to_left_right(rel_obj_heading)
                    object_dict[obj] = f'{rel_obj_heading}, {obj_data["distance"]:.2f}m'
                formatted_string += f'\n{direction} Objects in 3m: {object_dict}'
            else:
                formatted_string += f'\n{direction} Objects in 3m: None'

            # Add the candidate viewpoints to the formatted string
            if candidate_range.get(idx):
                formatted_string += f'\n{direction} Navigable Viewpoints:{candidate_range[idx]}'
            else:
                formatted_string += f'\n{direction} Navigable Viewpoints: None'
   
            # Add the formatted string to the list
            formatted_strings.append(formatted_string)
        
        # Join the formatted strings into a single output string
        output_string = '\n'.join(formatted_strings)
        
        return output_string

    def init_trajecotry(self, obs: List[dict]):
        """Initialize the trajectory with the given observation."""
        # Record the navigation path
        self.traj = [{
            'instr_id': ob['instr_id'],
            'path': [[ob['viewpoint']]],
            'details': [],
        } for ob in obs]
        # Record the history of actions taken
        self.agent_executor.agent.history = [f'Navigation start, no actions taken yet.\nCurrent viewpoint "{obs[0]["viewpoint"]}": Scene from the viewpoint is a {obs[0]["obs_summary"]}']
        if getattr(self.config, "use_topo_conact", False):
            self.agent_executor.agent.reset_topo_conact_state()
        elif getattr(self.config, "use_conact", False):
            self.agent_executor.agent.reset_conact_state()

    def _create_memory_update_tool(
            self,
            llm: BaseLanguageModel,
    ) -> Tool:
        """Create a tool that updates ConAct structured memory without moving."""

        def _memory_update(*args, **kwargs) -> str:
            raw_input = args[0] if args else kwargs.get("tool_input", "")
            parsed_input = _load_json_or_text(raw_input)
            agent = self.agent_executor.agent

            if agent.conact_memory_ready:
                if agent.conact_records is None:
                    agent.conact_records = []
                agent.conact_records.append({
                    "record_type": "context_action_rejected",
                    "step": len(agent.conact_records) + 1,
                    "tool": MEMORY_UPDATE_TOOL_NAME,
                    "reason": "current_observation_already_updated",
                    "raw_input": raw_input,
                    "parsed_input": parsed_input,
                })
                return (
                    "Memory update skipped: memory is already updated for the "
                    "current observation. Choose action_maker with a valid visible "
                    "viewpoint ID, or Final Answer if the destination is reached."
                )

            if agent.conact_memory_updates >= agent.conact_max_memory_updates:
                if agent.conact_records is None:
                    agent.conact_records = []
                agent.conact_records.append({
                    "record_type": "context_action_rejected",
                    "step": len(agent.conact_records) + 1,
                    "tool": MEMORY_UPDATE_TOOL_NAME,
                    "reason": "memory_budget_exhausted",
                    "raw_input": raw_input,
                    "parsed_input": parsed_input,
                })
                return (
                    "Memory update skipped: the memory_update budget for this "
                    "episode is exhausted. Choose action_maker with a valid visible "
                    "viewpoint ID, or Final Answer if the destination is reached."
                )

            folding_update = ""
            spatial_memory = ""
            recent_step_record = ""

            if isinstance(parsed_input, dict):
                folding_update = _json_or_text_to_str(
                    parsed_input.get("folding")
                    or parsed_input.get("folded_route_history")
                    or parsed_input.get("route_history")
                    or parsed_input.get("summary")
                )
                spatial_memory = _json_or_text_to_str(
                    parsed_input.get("spatial_memory")
                    or parsed_input.get("memory")
                    or parsed_input.get("memory_patch")
                )
                recent_step_record = _json_or_text_to_str(
                    parsed_input.get("recent_step_record")
                    or parsed_input.get("recent_record")
                    or parsed_input.get("navigation_observation")
                )
            elif isinstance(parsed_input, str):
                spatial_memory = parsed_input

            agent.folded_route_history = _append_compact_line(
                agent.folded_route_history, folding_update
            )
            if spatial_memory:
                agent.spatial_memory = spatial_memory
            if recent_step_record:
                agent.recent_step_record = recent_step_record
            agent.conact_memory_ready = True
            agent.conact_memory_updates += 1

            if agent.conact_records is None:
                agent.conact_records = []
            agent.conact_records.append({
                "record_type": "context_action",
                "step": len(agent.conact_records) + 1,
                "tool": MEMORY_UPDATE_TOOL_NAME,
                "raw_input": raw_input,
                "parsed_input": parsed_input,
                "folding_update": folding_update,
                "spatial_memory": agent.spatial_memory,
                "recent_step_record": agent.recent_step_record,
            })

            return (
                "Memory updated.\n"
                "Folded Route History:\n"
                f"{agent.folded_route_history or 'None yet.'}\n\n"
                "Spatial / Topological Memory:\n"
                f"{agent.spatial_memory or 'None yet.'}\n\n"
                "Recent Step Record:\n"
                f"{agent.recent_step_record or 'None yet.'}"
            )

        return Tool(
            name=MEMORY_UPDATE_TOOL_NAME,
            func=_memory_update,
            description=MEMORY_UPDATE_TOOL_DESCRIPTION,
        )

    def _create_make_action_tool(
            self,
            llm: BaseLanguageModel,
    ) -> Tool:
        """Create a tool to make single action prediction in MP3D.

        The tool is invoked with the simulation environment and records the
        action taken by the agent.
        The tool interacts with the environment to obtain the current observation, 
        uses the LLM to predict the next action, and to summarize the previous trajectory
        into history.
        """

        action_prompt = PromptTemplate(
            template=ACTION_PROMPT,
            input_variables=["action_plan", "observation", "history", "navigable_viewpoints"],
        )
        history_prompt = PromptTemplate(
            template=HISTORY_PROMPT,
            input_variables=["history", "previous_action", "observation"],
        )
        self.action_chain = LLMChain(llm=llm, prompt=action_prompt)
        self.history_chain = LLMChain(llm=llm, prompt=history_prompt)

        def _make_action(*args, **kwargs) -> str:
            '''Make single step action in MatterSim.'''
            # Get current observation
            cur_obs = self.env._get_obs()[0]

            # Get current feature
            feature = cur_obs['obs']
            heading = np.rad2deg(cur_obs['heading'])
            elevation = np.rad2deg(cur_obs['elevation'])
            objects = cur_obs['objects']
            orientation = f'\nheading: {heading:.2f}, elevation: {elevation:.2f}'
            navigable = cur_obs['candidate']
            candidate_ids = list(navigable.keys())
            if self.config.use_relative_angle:
                feature = self.modify_heading_angles(heading, feature, navigable, objects)
            if self.config.use_navigable:
                navigable = self.get_navigable_str(heading, elevation, navigable)

            if self.config.use_tool_chain:
                # Get current action plan
                action_plan = self.cur_action_plan
                # Single step action
                LLM_action_output = self.action_chain.run(
                    action_plan = action_plan, 
                    observation = feature, 
                    history = self.agent_executor.agent.history[-1], 
                    navigable_viewpoints = navigable
                )
                # Parse LLM output, action is the next viewpoint ID
                thought, action = self.parse_action(LLM_action_output)
            else:
                raw_action_input = args[0] if args else kwargs.get("tool_input", "")
                parsed_action_input = _load_json_or_text(str(raw_action_input))
                topo_context_action = None
                if isinstance(parsed_action_input, dict):
                    topo_context_action = parsed_action_input.get("context_action")
                    action = _json_or_text_to_str(
                        parsed_action_input.get("viewpoint_id")
                        or parsed_action_input.get("viewpoint")
                        or parsed_action_input.get("target")
                    )
                else:
                    action = str(raw_action_input)
                action = action.strip(" ").strip('"').strip("'")
                if getattr(self.config, "use_topo_conact", False) and topo_context_action is not None:
                    self.agent_executor.agent.apply_topo_context_action(
                        topo_context_action,
                        current_viewpoint=cur_obs["viewpoint"],
                        visible_candidates=candidate_ids,
                        source="same_turn_before_navigation",
                    )

            # Make the action in Simulator
            if action not in self.env.env.sims[0].navigable_dict.keys():
                # Update history
                history = f'ViewpointID "{action}" is not valid, no action taken for the agent.'
                self.agent_executor.agent.history.append(history)
                if self.config.use_navigable:
                    return f"\nViewpointID '{action}' is not valid, agent not moved. DO NOT fabricate nonexistent IDs. The navigable viewpoints you can choose from current viewpoints are: {[key for key in navigable.keys()]}.\n\tCurrent Viewpoint:\n{feature}\n\tNavigable Viewpoints:\n{navigable}"
                else:
                    return f"\nViewpointID '{action}' is not valid, agent not moved. DO NOT fabricate nonexistent IDs. The navigable viewpoints you can choose from current viewpoints are: {[key for key in navigable.keys()]}.\n\tCurrent Viewpoint:\n{feature}"
            else:
                turned_angle, new_obs = self.make_equiv_action([action])
                if getattr(self.config, "use_topo_conact", False):
                    self.agent_executor.agent.record_topo_navigation(
                        cur_obs["viewpoint"], action, turned_angle
                    )

            # Update the current feature
            new_feature = new_obs['obs']
            new_feature_sum = new_obs['obs_summary']
            new_navigable = new_obs['candidate']
            new_objects = new_obs['objects']
            new_heading = np.rad2deg(new_obs['heading'])
            new_elevation = np.rad2deg(new_obs['elevation'])
            if self.config.use_relative_angle:
                new_feature = self.modify_heading_angles(new_heading, new_feature, new_navigable, new_objects)
            new_orientation = f'\nheading: {new_heading:.2f}, elevation: {new_elevation:.2f}'
            if self.config.use_navigable:
                new_navigable = self.get_navigable_str(new_heading, new_elevation, new_navigable)

            # Update history
            if self.config.use_history_chain:
                history = self.history_chain.run(
                    observation = new_feature_sum, 
                    history = self.agent_executor.agent.history[-1], 
                    previous_action = turned_angle
                )
            else:
                history = self.get_history(new_obs, turned_angle)
            
            self.agent_executor.agent.history.append(history)
            if getattr(self.config, "use_conact", False):
                self.agent_executor.agent.conact_memory_ready = False
            # Record single step detail
            if self.config.use_tool_chain:
                detail = {
                    "viewpointID": action,
                    "turned_angle": turned_angle,
                    "acion_maker_thought": thought,
                    "feature": new_feature,
                    "history": self.agent_executor.agent.history[-1],
                }
            else:
                detail = {
                    "viewpointID": action,
                    "turned_angle": turned_angle,
                    "feature": new_feature,
                    "history": self.agent_executor.agent.history[-1],
                }
            self.traj[0]['details'].append(detail)
            # Return LLM chain output as the observation of tool
            if self.config.use_tool_chain:
                return f"\n\tAction_maker Thought:\n{thought}\n\tAction_maker Action:\n{turned_angle}\n\tCurrent Viewpoint:\n{new_feature}\n\tNavigable Viewpoints:\n{new_navigable}"
            elif self.config.use_relative_angle:
                if self.config.use_navigable:
                    return f"\n\tCurrent Viewpoint:\n{new_feature}\n\tNavigable Viewpoints:\n{new_navigable}"
                else:
                    return f'\nCurrent Viewpoint "{action}":\n{new_feature}'
            else:
                if self.config.use_navigable:
                    return f"\n\tCurrent Orientation:\n{new_orientation}\n\tCurrent Viewpoint:\n{new_feature}\n\tNavigable Viewpoints:\n{new_navigable}"
                else:
                    return f"\n\tCurrent Orientation:\n{new_orientation}\n\tCurrent Viewpoint:\n{new_feature}"
                

        return Tool(
            name=MAKE_ACTION_TOOL_NAME,
            func=_make_action,
            description=MAKE_ACTION_TOOL_DESCRIPTION,
        )

    def _create_back_trace_tool(
            self,
            llm: BaseLanguageModel,
    ) -> Tool:
        """Create a tool to back trace during navigation.

        The tool is invoked with the history of navigation trajectory.
        Using the LLM to find a viewpoint on the trajectory to back trace to.
        """
        prompt = PromptTemplate(
            template=BACK_TRACE_PROMPT,
            input_variables=["action_plan", "history", "observation"],
        )

        chain = LLMChain(llm=llm, prompt=prompt)

        def _back_trace(*args, **kwargs) -> str:
            '''Back trace the action plan.'''
            cur_obs = self.env._get_obs()[0]

            # Get current feature
            feature = cur_obs['obs']
            navigable = cur_obs['candidate']
            objects = cur_obs['objects']
            heading = np.rad2deg(cur_obs['heading'])
            elevation = np.rad2deg(cur_obs['elevation'])
            orientation = f'\nheading: {heading:.2f}, elevation: {elevation:.2f}'
            if self.config.use_relative_angle:
                feature = self.modify_heading_angles(heading, feature, navigable, objects)
            if self.config.use_navigable:
                navigable = self.get_navigable_str(heading, elevation, navigable)

            if self.config.use_tool_chain:
                # Get current action plan
                action_plan = self.cur_action_plan
                # Get all previous viewpoints observation
                previous_vp = self.get_his_viewpoints()
                # Back trace
                LLM_output = chain.run(action_plan = action_plan, observation = previous_vp, history = self.agent_executor.agent.history[-1])
                # Parse LLM output, action is the next viewpoint ID
                thought, action = self.parse_action(LLM_output)
            else:
                action = args[0].strip(" ").strip('"').strip("'")

            # Make the action in Simulator
            if action not in self.env.env.sims[0].navigable_dict.keys():
                if self.config.use_navigable:
                    return f"\nViewpointID '{action}' is not valid. DO NOT fabricate nonexistent IDs.\n\tCurrent Orientation:\n{orientation}\n\tCurrent Viewpoint:\n{feature}\n\tNavigable Viewpoints:\n{navigable}"
                else:
                    return f"\nViewpointID '{action}' is not valid. DO NOT fabricate nonexistent IDs.\n\tCurrent Orientation:\n{orientation}\n\tCurrent Viewpoint:\n{feature}"
            else:
                _, new_obs = self.make_equiv_action([action])
            
            # Update the current feature
            new_feature = new_obs['obs']
            new_navigable = new_obs['candidate']
            new_objects = new_obs['objects']
            new_heading = np.rad2deg(new_obs['heading'])
            new_elevation = np.rad2deg(new_obs['elevation'])
            new_orientation = f'\nheading: {new_heading:.2f}, elevation: {new_elevation:.2f}'
            if self.config.use_relative_angle:
                new_feature = self.modify_heading_angles(new_heading, new_feature, new_navigable, new_objects)
            if self.config.use_navigable:
                new_navigable = self.get_navigable_str(new_heading, new_elevation, new_navigable)

            # Update history
            history = self.get_history(new_obs, 'Seems going in a wrong way, back trace to a previous point.')
            self.agent_executor.agent.history.append(history)
            # Record single step detail
            if self.config.use_tool_chain:
                return f"\tBack_tracer Thought:\n{thought}\n\tCurrent Viewpoint:\n{new_feature}\n\tNavigable Viewpoints:\n{new_navigable}"
            elif self.config.use_relative_angle:
                if self.config.use_navigable:
                    return f"\n\tCurrent Viewpoint:\n{new_feature}\n\tNavigable Viewpoints:\n{new_navigable}"
                else:
                    return f"\nCurrent Viewpoint:{action}\n{new_feature}"
            else:
                if self.config.use_navigable:
                    return f"\n\tCurrent Orientation:\n{new_orientation}\n\tCurrent Viewpoint:\n{new_feature}\n\tNavigable Viewpoints:\n{new_navigable}"
                else:
                    return f"\n\tCurrent Orientation:\n{new_orientation}\n\tCurrent Viewpoint:\n{new_feature}"

        return Tool(
            name=BACK_TRACE_TOOL_NAME,
            func=_back_trace,
            description=BACK_TRACE_TOOL_DESCRIPTION,
        )

    def create_vln_agent(
        self,
    ) -> AgentExecutor:
        """Instantiate API planner and controller for a given trajectory.

        We use a top-level "orchestrator" agent to invoke the planner and controller,
        rather than a top-level planner
        that invokes a controller with its plan. This is to keep the planner simple.
        """

        self.action_maker = self._create_make_action_tool(self.llm)
        self.memory_update = self._create_memory_update_tool(self.llm)
        self.back_tracer = self._create_back_trace_tool(self.llm)

        tools = [
            self.action_maker,
            self.back_tracer
        ]

        if self.config.use_tool_chain:
            prompt = PromptTemplate(
                template=VLN_ORCHESTRATOR_PROMPT,
                input_variables=["action_plan", "init_observation", "observation", "agent_scratchpad"],
                partial_variables={
                    "tool_names": ", ".join([tool.name for tool in tools]),
                    "tool_descriptions": "\n".join(
                        [f"{tool.name}: {tool.description}" for tool in tools]
                    ),
                },
            )
        elif self.config.use_single_action:
            if getattr(self.config, "use_topo_conact", False):
                tools = [self.action_maker]
            elif getattr(self.config, "use_conact", False):
                tools = [self.memory_update, self.action_maker]
            else:
                tools = [self.action_maker]
            if getattr(self.config, "use_topo_conact", False):
                prompt_template = VLN_TOPO_CONACT_PROMPT
                partial_variables = {
                    "topo_context_action_description": TOPO_CONTEXT_ACTION_DESCRIPTION,
                    "tool_descriptions": "\n".join(
                        [f"{tool.name}: {tool.description}" for tool in tools]
                    ),
                }
            elif getattr(self.config, "use_conact", False):
                prompt_template = VLN_CONACT_PROMPT
                partial_variables = {
                    "conact_max_memory_updates": str(
                        getattr(self.config, "conact_max_memory_updates", 4)
                    ),
                    "tool_descriptions": "\n".join(
                        [f"{tool.name}: {tool.description}" for tool in tools]
                    ),
                }
            else:
                prompt_template = (
                    VLN_GPT4_PROMPT if self.config.llm_model_name == 'gpt-4' else VLN_GPT35_PROMPT
                )
                partial_variables = {
                    "tool_names": ", ".join([tool.name for tool in tools]),
                    "tool_descriptions": "\n".join(
                        [f"{tool.name}: {tool.description}" for tool in tools]
                    ),
                }
            prompt = PromptTemplate(
                template=prompt_template,
                input_variables=["action_plan", "init_observation", "agent_scratchpad"],
                partial_variables=partial_variables,
            )
        else:
            prompt = PromptTemplate(
                template=VLN_ORCHESTRATOR_PROMPT,
                input_variables=["action_plan", "init_observation", "agent_scratchpad"],
                partial_variables={
                    "tool_names": ", ".join([tool.name for tool in tools]),
                    "tool_descriptions": "\n".join(
                        [f"{tool.name}: {tool.description}" for tool in tools]
                    ),
                },
            )
        agent = VLNAgent(
            llm_chain=LLMChain(llm=self.llm, prompt=prompt),
            allowed_tools=[tool.name for tool in tools],
            output_parser = self.output_parser,
            use_conact=getattr(self.config, "use_conact", False),
            use_topo_conact=getattr(self.config, "use_topo_conact", False),
            conact_max_memory_updates=getattr(
                self.config, "conact_max_memory_updates", 4
            ),
        )
        return AgentExecutor.from_agent_and_tools(
            agent=agent, 
            tools=tools, 
            verbose=True, 
            handle_parsing_errors = True,
            return_intermediate_steps=True,
            max_iterations=self.config.max_iterations,
        )
    
    def make_equiv_action(self, actions: List[str]) -> str:
        """
        Interface between Panoramic view and Egocentric view
        Take in the next viewpoint ID and move the agent to that viewpoint
        return the turned angle and new observation
        """
        def normalize_angle(angle):
            while angle > 180:
                angle -= 360
            while angle <= -180:
                angle += 360
            return angle

        def angle_to_left_right(angle):
            return f"left {-angle:.2f}" if angle < 0 else f"right {angle:.2f}"
        
        # Get current agent facing angle
        cur_obs = self.env._get_obs()[0]
        cur_heading = np.rad2deg(cur_obs['heading'])
        # Make the action
        new_obs = self.env.step(actions)[0]
        new_heading = np.rad2deg(new_obs['heading'])
        # Record the trajectory
        self.traj[0]['path'].append(self.env.env.sims[0].gmap.bfs_shortest_path(cur_obs['viewpoint'], actions[0])[1:])
        # Calculate the turned angle
        turned_angle = new_heading - cur_heading
        # Generate action description
        cur_heading = angle_to_left_right(normalize_angle(cur_heading))
        new_heading = angle_to_left_right(normalize_angle(new_heading))
        action_description = f'Turn heading direction {turned_angle:.2f} degrees from {cur_heading} to {new_heading}.'
        return action_description, new_obs

    def rollout(self, reset=True):
        if reset:  # Reset env
            obs = self.env.reset()
        else:
            obs = self.env._get_obs()

        # Initialize the trajectory
        self.init_trajecotry(obs)

        instructions = [ob['instruction'] for ob in obs]

        for i, init_ob in enumerate(obs):
            iid = init_ob['instr_id']
            if iid in self.results:
                self.traj[i] = copy.deepcopy(self.results[iid])
                continue

            if self.config.load_instruction:
                self.cur_action_plan = instructions[i]
            elif self.config.load_action_plan:
                self.cur_action_plan = init_ob['action_plan']
            else:
                self.cur_action_plan = self.plan_chain.run(instruction=instructions[i])

            # Take the first action
            if self.config.use_tool_chain:
                first_obs = self.action_maker('')
                input = {
                    'action_plan': self.cur_action_plan,
                    'init_observation': init_ob['obs_summary'],
                    'observation': first_obs,
                }
            else:
                # Get current feature
                feature = init_ob['obs']
                navigable = init_ob['candidate']
                objects = init_ob['objects']
                heading = np.rad2deg(init_ob['heading'])
                elevation = np.rad2deg(init_ob['elevation'])
                orientation = f'\nheading: {heading:.2f}, elevation: {elevation:.2f}'
                if self.config.use_relative_angle:
                    feature = self.modify_heading_angles(heading, feature, navigable, objects)
                if self.config.use_navigable:
                    navigable = self.get_navigable_str(heading, elevation, navigable)

                if self.config.use_relative_angle:
                    if self.config.use_navigable:
                        init_observation = f"\n\tCurrent Viewpoint:\n{feature}\n\tNavigable Viewpoints:\n{navigable}"
                    else:
                        init_observation = f"\n\tCurrent Viewpoint:\n{feature}"
                else:
                    if self.config.use_navigable:
                        init_observation = f"\n\tCurrent Orientation:\n{orientation}\n\tCurrent Viewpoint:\n{feature}\n\tNavigable Viewpoints:\n{navigable}"
                    else:
                        init_observation = f"\n\tCurrent Orientation:\n{orientation}\n\tCurrent Viewpoint:\n{feature}"

                input = {
                    'action_plan': self.cur_action_plan,
                    'init_observation': init_observation,
                }
            output = self.agent_executor(input)

            self.traj[i]['llm_output'] = output['output']
            self.traj[i]['action_plan'] = output['action_plan']
            # extract agent's thought from llm output
            intermediate_steps = output['intermediate_steps']
            self.traj[i]['llm_thought'] = []
            self.traj[i]['llm_observation'] = []
            for action, observation in intermediate_steps:
                thought = action.log
                self.traj[i]['llm_thought'].append(thought)
                self.traj[i]['llm_observation'].append(observation)
            if getattr(self.config, "use_conact", False) or getattr(self.config, "use_topo_conact", False):
                self.traj[i]['conact_state'] = self.agent_executor.agent.get_conact_state()
                self.traj[i]['conact_records'] = self.agent_executor.agent.conact_records or []

        return self.traj
