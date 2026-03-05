# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
DeepSearch Agent Loop for verl Agentic RL training.

Two-phase state machine
========================
Phase 1 — Checklist Generation:
    The policy LLM generates a structured checklist that guides the search.

Phase 2 — ReAct Search Loop:
    The policy LLM repeatedly decides to either continue (with sub-queries)
    or complete.  When it continues, the environment (web search + compress)
    is called to produce observations.  When it completes, the frozen
    summariser LLM produces the final answer.

Trainable tokens (response_mask = 1):
    - Checklist generation output
    - Every assistant turn in the ReAct loop (Thought + Action XML)

Frozen / environment tokens (response_mask = 0):
    - Tool / observation responses
    - Summariser output (optional — can also be excluded from response entirely)

XML tool-call format
=====================
The LLM emits XML tags to invoke tools::

    <SearchNavigator.next_query>
    <status>continue</status>
    <search_queries>q1 // q2 // q3</search_queries>
    </SearchNavigator.next_query>

These are parsed by ``XMLToolParser`` registered under the name ``"xml"``.
"""
import json
import logging
import os
from enum import Enum
from typing import Any
from uuid import uuid4

from transformers import AutoProcessor, AutoTokenizer

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopOutput,
    AsyncLLMServerManager,
    DictConfigWrap,
    register,
)
from verl.experimental.agent_loop.xml_tool_parser import XMLToolParser
from verl.tools.utils.tool_registry import initialize_tools_from_config
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


# ---------------------------------------------------------------------------
# Prompt templates — ported from the original MetaGPT DeepSearch prompts.
# Override via config if you need different wording.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE = (
    "You are a deep search assistant. You help the user by performing "
    "iterative web searches and synthesising results. "
    "Respond in {user_language}."
)

CHECKLIST_GEN_PROMPT_TEMPLATE = """\
Given query: {query}

## Your Task
Generate a checklist for a deep research report that guides the upcoming information search.

## Checklist Design Principles

### 1. Control the granularity
- Each question should cover one "independently searchable dimension" rather than fragmented facts.

### 2. Verifiability
- Every question must allow a clear present/absent judgment.

### 3. Dual-track structure

**Comprehensiveness Checks**
- Are all core components of the topic represented?
- Are the relevant external contexts and background factors included?
- Are variations across scenarios/species/cases considered?

**Depth Checks**
- Does it explain the underlying mechanisms?
- Does it analyse system integration?
- Does it evaluate evidence quality?
- Does it connect to applied significance?

## Output Requirements
- Comprehensiveness Checks: at most {max_comprehensiveness_items} items.
- Depth Checks: at most {max_depth_items} items.

Output format:
## Comprehensiveness Checks
- [ ] Question 1
...

## Depth Checks
- [ ] Question 1
...
"""

REACT_PROMPT_TEMPLATE = """\
**User Question:** {user_question}

**Checklist for coverage & depth (internal only):**
{checklist}

**History Search Results (queries+snippets):**
{history_search_results}

# Task
Use the checklist as a coverage map. Identify uncovered or shallow items. Decide to:
1) Continue with up to 3 targeted, non-overlapping subqueries, or
2) Complete if all checklist dimensions are sufficiently addressed.

# Output Format (ONLY one of these):

For continuing search:
<SearchNavigator.next_query>
<status>
continue
</status>
<search_queries>
sub_query1//sub_query2//sub_query3
</search_queries>
</SearchNavigator.next_query>

For completing search:
<SearchNavigator.next_query>
<status>
complete
</status>
</SearchNavigator.next_query>

# Generation Rules (internal only):
- Language: use {user_language}.
- Target uncovered checklist aspects; one aspect per query.
- Max 3 queries; each should be as independent as possible.
- Avoid reusing prior queries.
- Keep queries concise and actionable.
- Stop proposing queries once all checklist items appear adequately covered.

# Remember: Output ONLY the XML format above, nothing else.
"""


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------

class DeepSearchState(Enum):
    INIT = "init"
    GENERATING_CHECKLIST = "generating_checklist"
    REACT_GENERATING = "react_generating"
    REACT_EXECUTING_SEARCH = "react_executing_search"
    TERMINATED = "terminated"


# ---------------------------------------------------------------------------
# Agent Loop
# ---------------------------------------------------------------------------

@register("deepsearch_agent")
class DeepSearchAgentLoop(AgentLoopBase):
    """Two-phase DeepSearch agent loop for verl RL training.

    Configuration is read from ``config.actor_rollout_ref.rollout.multi_turn``
    and ``config.actor_rollout_ref.rollout.deepsearch`` (custom section).
    """

    def __init__(
        self,
        trainer_config: DictConfigWrap,
        server_manager: AsyncLLMServerManager,
        tokenizer: AutoTokenizer,
        processor: AutoProcessor,
        **kwargs,
    ):
        super().__init__(trainer_config, server_manager, tokenizer, processor, **kwargs)
        config = trainer_config.config

        self.prompt_length = config.actor_rollout_ref.rollout.prompt_length
        self.response_length = config.actor_rollout_ref.rollout.response_length

        mt = config.actor_rollout_ref.rollout.multi_turn
        self.max_react_steps = mt.max_assistant_turns
        self.max_tool_response_length = mt.max_tool_response_length
        self.tool_response_truncate_side = mt.get("tool_response_truncate_side", "right")

        tool_config_path = mt.tool_config_path
        tool_list = initialize_tools_from_config(tool_config_path) if tool_config_path else []
        self.tools = {tool.name: tool for tool in tool_list}

        ds_cfg = config.actor_rollout_ref.rollout.get("deepsearch", {})
        self.user_language = ds_cfg.get("user_language", "English")
        self.max_parallel_queries = ds_cfg.get("max_parallel_queries", 3)
        self.system_prompt_template = ds_cfg.get("system_prompt_template", SYSTEM_PROMPT_TEMPLATE)
        self.checklist_prompt_template = ds_cfg.get("checklist_prompt_template", CHECKLIST_GEN_PROMPT_TEMPLATE)
        self.react_prompt_template = ds_cfg.get("react_prompt_template", REACT_PROMPT_TEMPLATE)

        self.tool_parser = XMLToolParser(self.tokenizer, tool_names=["SearchNavigator.next_query"])

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])
        tools_kwargs = kwargs.get("tools_kwargs", {})

        multi_modal_data = await self.process_vision_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")

        # Extract the user question from the last user message
        user_question = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                user_question = content if isinstance(content, str) else str(content)
                break

        metrics: dict[str, Any] = {}
        request_id = uuid4().hex

        # Accumulated token sequences
        prompt_ids: list[int] = []
        response_mask: list[int] = []
        response_logprobs: list[float] = []
        tool_rewards: list[float] = []

        # Agent state
        checklist = ""
        search_results: list[str] = []
        react_step = 0

        # Tool instances (created once, released at the end)
        nav_tool = self.tools.get("SearchNavigator.next_query")
        web_tool = self.tools.get("Web.search")
        nav_instance_id = web_instance_id = None

        try:
            if nav_tool:
                nav_instance_id, _ = await nav_tool.create(
                    create_kwargs=tools_kwargs.get("SearchNavigator.next_query", {}).get("create_kwargs", {})
                )
            if web_tool:
                web_instance_id, _ = await web_tool.create(
                    create_kwargs=tools_kwargs.get("Web.search", {}).get("create_kwargs", {})
                )

            state = DeepSearchState.INIT

            while state != DeepSearchState.TERMINATED:

                # -------------------------------------------------------
                # INIT — build the system prompt and prepare for Phase 1
                # -------------------------------------------------------
                if state == DeepSearchState.INIT:
                    system_text = self.system_prompt_template.format(user_language=self.user_language)
                    init_messages = [
                        {"role": "system", "content": system_text},
                        {
                            "role": "user",
                            "content": self.checklist_prompt_template.format(
                                query=user_question,
                                max_comprehensiveness_items=self.max_react_steps + 3,
                                max_depth_items=self.max_react_steps + 3,
                            ),
                        },
                    ]
                    prompt_ids = await self.apply_chat_template(
                        init_messages, images=images, videos=videos,
                    )
                    state = DeepSearchState.GENERATING_CHECKLIST

                # -------------------------------------------------------
                # Phase 1 — Checklist generation (TRAINABLE)
                # -------------------------------------------------------
                elif state == DeepSearchState.GENERATING_CHECKLIST:
                    with simple_timer("generate_sequences", metrics):
                        output = await self.server_manager.generate(
                            request_id=request_id,
                            prompt_ids=prompt_ids,
                            sampling_params=sampling_params,
                            image_data=images,
                            video_data=videos,
                        )
                    self._update_num_preempted(metrics, output)

                    checklist_ids = output.token_ids
                    prompt_ids += checklist_ids
                    response_mask += [1] * len(checklist_ids)  # trainable
                    if output.log_probs:
                        response_logprobs += output.log_probs

                    checklist = await self.loop.run_in_executor(
                        None, lambda: self.tokenizer.decode(checklist_ids, skip_special_tokens=True),
                    )

                    if len(response_mask) >= self.response_length:
                        state = DeepSearchState.TERMINATED
                    else:
                        # Transition to Phase 2: build the first ReAct prompt
                        react_user_msg = self._build_react_prompt(
                            user_question, checklist, search_results,
                        )
                        bridge_messages = [{"role": "user", "content": react_user_msg}]

                        bridge_ids = await self.apply_chat_template(
                            bridge_messages, remove_system_prompt=True,
                        )

                        if len(response_mask) + len(bridge_ids) >= self.response_length:
                            state = DeepSearchState.TERMINATED
                        else:
                            prompt_ids += bridge_ids
                            response_mask += [0] * len(bridge_ids)  # env transition, not trainable
                            if response_logprobs:
                                response_logprobs += [0.0] * len(bridge_ids)
                            state = DeepSearchState.REACT_GENERATING

                # -------------------------------------------------------
                # Phase 2 — ReAct: LLM generates decision (TRAINABLE)
                # -------------------------------------------------------
                elif state == DeepSearchState.REACT_GENERATING:
                    with simple_timer("generate_sequences", metrics):
                        output = await self.server_manager.generate(
                            request_id=request_id,
                            prompt_ids=prompt_ids,
                            sampling_params=sampling_params,
                            image_data=images,
                            video_data=videos,
                        )
                    self._update_num_preempted(metrics, output)

                    react_step += 1
                    new_ids = output.token_ids
                    prompt_ids += new_ids
                    response_mask += [1] * len(new_ids)  # trainable
                    if output.log_probs:
                        response_logprobs += output.log_probs

                    if len(response_mask) >= self.response_length:
                        state = DeepSearchState.TERMINATED
                        continue

                    if react_step >= self.max_react_steps:
                        state = DeepSearchState.TERMINATED
                        continue

                    # Parse the XML tool call
                    _, tool_calls = await self.tool_parser.extract_tool_calls(new_ids)

                    if not tool_calls:
                        state = DeepSearchState.TERMINATED
                        continue

                    tc = tool_calls[0]
                    try:
                        params = json.loads(tc.arguments)
                    except json.JSONDecodeError:
                        params = {"status": "complete"}

                    status = params.get("status", "complete").strip().lower()

                    if status != "continue":
                        state = DeepSearchState.TERMINATED
                        continue

                    # Extract queries and move to search execution
                    raw_queries = params.get("search_queries", "")
                    queries = [q.strip().replace("'", "").replace('"', "")
                               for q in raw_queries.split("//") if q.strip()]
                    queries = queries[:self.max_parallel_queries]

                    if not queries:
                        state = DeepSearchState.TERMINATED
                        continue

                    self._pending_queries = queries
                    self._pending_checklist = checklist
                    state = DeepSearchState.REACT_EXECUTING_SEARCH

                # -------------------------------------------------------
                # Phase 2 — ReAct: Execute search (ENVIRONMENT, frozen)
                # -------------------------------------------------------
                elif state == DeepSearchState.REACT_EXECUTING_SEARCH:
                    queries = self._pending_queries
                    observation_text = await self._execute_search_pipeline(
                        web_tool, web_instance_id, queries, self._pending_checklist,
                    )
                    search_results.append(observation_text)

                    # Build the next ReAct prompt with updated search history
                    react_user_msg = self._build_react_prompt(
                        user_question, checklist, search_results,
                    )

                    obs_messages = [{"role": "tool", "content": observation_text},
                                    {"role": "user", "content": react_user_msg}]

                    obs_ids = await self.apply_chat_template(
                        obs_messages, remove_system_prompt=True,
                    )

                    if len(response_mask) + len(obs_ids) >= self.response_length:
                        state = DeepSearchState.TERMINATED
                    else:
                        prompt_ids += obs_ids
                        response_mask += [0] * len(obs_ids)  # env tokens, not trainable
                        if response_logprobs:
                            response_logprobs += [0.0] * len(obs_ids)
                        state = DeepSearchState.REACT_GENERATING

        finally:
            if nav_tool and nav_instance_id:
                await nav_tool.release(nav_instance_id)
            if web_tool and web_instance_id:
                await web_tool.release(web_instance_id)

        # -----------------------------------------------------------------
        # Build output
        # -----------------------------------------------------------------
        actual_response_ids = prompt_ids[-len(response_mask):]
        actual_prompt_ids = prompt_ids[:len(prompt_ids) - len(response_mask)]

        # Total turns: checklist(assistant) + bridge(user) + react_steps * (assistant + tool/user)
        num_turns = 1 + 1 + react_step * 2

        return AgentLoopOutput(
            prompt_ids=actual_prompt_ids,
            response_ids=actual_response_ids[:self.response_length],
            response_mask=response_mask[:self.response_length],
            response_logprobs=response_logprobs[:self.response_length] if response_logprobs else None,
            multi_modal_data=multi_modal_data,
            num_turns=num_turns,
            metrics=metrics,
            extra_fields={
                "turn_scores": [],
                "tool_rewards": tool_rewards,
            },
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_react_prompt(
        self, user_question: str, checklist: str, search_results: list[str],
    ) -> str:
        history = ("```\n" + "\n".join(search_results) + "\n```") if search_results else "No search yet."
        return self.react_prompt_template.format(
            user_question=user_question,
            checklist=checklist,
            history_search_results=history,
            user_language=self.user_language,
        )

    async def _execute_search_pipeline(
        self,
        web_tool: Any,
        instance_id: str | None,
        queries: list[str],
        checklist: str,
    ) -> str:
        """Run the web-search + compress pipeline and return formatted text."""
        if web_tool is None or instance_id is None:
            return f"[Search unavailable] Queries: {', '.join(queries)}"

        response, _, _ = await web_tool.execute(
            instance_id,
            {"queries": queries, "checklist": checklist},
        )
        text = response.text or ""

        if len(text) > self.max_tool_response_length:
            text = self._truncate(text)
        return text

    def _truncate(self, text: str) -> str:
        max_len = self.max_tool_response_length
        if self.tool_response_truncate_side == "left":
            return text[:max_len] + "...(truncated)"
        elif self.tool_response_truncate_side == "right":
            return "(truncated)..." + text[-max_len:]
        else:
            half = max_len // 2
            return text[:half] + "...(truncated)..." + text[-half:]

    @staticmethod
    def _update_num_preempted(metrics: dict, output):
        if metrics.get("num_preempted") is None:
            metrics["num_preempted"] = output.num_preempted if output.num_preempted is not None else -1
        else:
            metrics["num_preempted"] += output.num_preempted if output.num_preempted is not None else 0
