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
verl Tool adapters for the DeepSearch agent.

These wrap the original MetaGPT search / compress / summarise helpers into
``BaseTool`` instances so they can be driven by the ``DeepSearchAgentLoop``
state machine and registered via ``tool_config.yaml``.
"""
import asyncio
import json
import logging
import os
from typing import Any, Optional
from uuid import uuid4

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DeepSearchNavigatorTool(BaseTool):
    """Adapter for ``SearchNavigator.next_query``.

    This tool is purely a *signalling* tool — the LLM outputs it to tell the
    agent loop whether to continue searching or stop, along with the next
    batch of sub-queries.  The actual web search & compression pipeline is
    executed by the agent loop itself (via ``DeepSearchWebTool``), so this
    tool simply returns the parsed decision.
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema | None = None):
        if tool_schema is None:
            tool_schema = OpenAIFunctionToolSchema.model_validate({
                "type": "function",
                "function": {
                    "name": "SearchNavigator.next_query",
                    "description": (
                        "Decide whether to continue deep-search with new sub-queries or to complete. "
                        "Output status='continue' with search_queries, or status='complete'."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "status": {
                                "type": "string",
                                "description": "Either 'continue' or 'complete'.",
                            },
                            "search_queries": {
                                "type": "string",
                                "description": "Up to 3 sub-queries separated by '//'.",
                            },
                        },
                        "required": ["status"],
                    },
                },
            })
        super().__init__(config, tool_schema)
        self._instance_dict: dict[str, dict] = {}

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())
        self._instance_dict[instance_id] = {}
        return instance_id, ToolResponse()

    @rollout_trace_op
    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs
    ) -> tuple[ToolResponse, float, dict]:
        status = parameters.get("status", "complete").strip().lower()
        search_queries = parameters.get("search_queries", "")

        self._instance_dict[instance_id]["status"] = status
        self._instance_dict[instance_id]["search_queries"] = search_queries

        if status == "continue" and search_queries:
            return (
                ToolResponse(text=f"Acknowledged. Executing search for: {search_queries}"),
                0.0,
                {"status": status},
            )
        return (
            ToolResponse(text="Search complete. Proceeding to summarise."),
            0.0,
            {"status": "complete"},
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)


class DeepSearchWebTool(BaseTool):
    """Adapter that wraps the original ``WebSearchEngine`` + optional
    ``ChunkFilteringStrategy`` compress pipeline.

    Unlike ``DeepSearchNavigatorTool`` this is *not* called directly by
    the LLM.  The agent loop invokes it programmatically after the
    navigator tool signals ``status=continue``.
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema | None = None):
        if tool_schema is None:
            tool_schema = OpenAIFunctionToolSchema.model_validate({
                "type": "function",
                "function": {
                    "name": "Web.search",
                    "description": "Execute a web search query and return compressed results.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query.",
                            },
                        },
                        "required": ["query"],
                    },
                },
            })
        super().__init__(config, tool_schema)
        self._instance_dict: dict[str, dict] = {}

        self.search_engine = self._init_search_engine(config)
        self.compress_strategy = self._init_compress_strategy(config)

    # ------------------------------------------------------------------
    # Lazy initialisers — import only when actually needed so that verl
    # does not hard-depend on metagpt / context_compress_strategies.
    # ------------------------------------------------------------------
    @staticmethod
    def _init_search_engine(config: dict):
        from metagpt.actions.dr.websearch import WebSearchEngine

        search_cfg = config.get("search_engine", {})
        return WebSearchEngine(
            search_engine_type=search_cfg.get("search_engine_type", "google"),
            api_config=search_cfg.get("api_config", {}),
            max_chars_per_page=search_cfg.get("max_chars_per_page", 8000),
        )

    @staticmethod
    def _init_compress_strategy(config: dict):
        compress_cfg = config.get("compress", {})
        method = compress_cfg.get("method")
        if method == "chunk_filtering":
            from context_compress_strategies.chunk_filtering import ChunkFilteringStrategy

            return ChunkFilteringStrategy(
                chunk_char_limit=compress_cfg.get("chunk_char_limit", 500),
                model=compress_cfg.get("model"),
                api_key=compress_cfg.get("api_key"),
                base_url=compress_cfg.get("base_url"),
                verbose=compress_cfg.get("verbose", False),
            )
        return None

    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())
        self._instance_dict[instance_id] = {
            "search_step": 0,
            "search_results": [],
            "refs": [],
        }
        return instance_id, ToolResponse()

    @rollout_trace_op
    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs
    ) -> tuple[ToolResponse, float, dict]:
        """Run the full search-compress-format pipeline for a batch of queries.

        ``parameters`` should contain:
            - queries (list[str]): sub-queries to search
            - checklist (str, optional): current checklist for compress context
        """
        from metagpt.utils.dr.format_func import (
            encode_search_results,
            format_search_results_with_citation_and_encode,
        )

        queries = parameters.get("queries", [])
        checklist = parameters.get("checklist", "")

        if not queries:
            return ToolResponse(text="No queries provided."), 0.0, {}

        inst = self._instance_dict.get(instance_id, {})
        search_step = inst.get("search_step", 0)
        all_formatted: list[str] = []

        async def _run_single(query: str):
            return await self.search_engine.run(query, flag="deep_search")

        tasks = [asyncio.create_task(_run_single(q)) for q in queries]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for query, result in zip(queries, results):
            if isinstance(result, Exception):
                logger.warning(f"Search failed for '{query}': {result}")
                continue

            search_result = encode_search_results(result, search_step)

            if self.compress_strategy is not None:
                search_result = await self.compress_strategy.process(
                    query=query, search_results=search_result, checklist=checklist,
                )

            formatted = format_search_results_with_citation_and_encode(search_result)
            all_formatted.append(formatted)

            inst.setdefault("search_results", []).append(formatted)
            inst.setdefault("refs", []).extend(search_result)
            search_step += 1

        inst["search_step"] = search_step

        combined = "\n".join(all_formatted)
        return ToolResponse(text=combined), 0.0, {"num_queries": len(queries)}

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)
