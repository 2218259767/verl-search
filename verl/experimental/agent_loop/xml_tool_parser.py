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
"""XML-tag based tool parser for MetaGPT-style function calling.

Parses XML blocks like:
    <ToolName.method>
    <param1>value1</param1>
    <param2>value2</param2>
    </ToolName.method>

into FunctionCall(name="ToolName.method", arguments='{"param1": "value1", "param2": "value2"}')
"""
import json
import logging
import os

import regex

from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.utils.ray_utils import get_event_loop
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@ToolParser.register("xml")
class XMLToolParser(ToolParser):
    """Parser for XML-tag style tool calls used by MetaGPT / DeepSearch agents.

    Supports a configurable set of known tool names. Each XML block is parsed
    into a FunctionCall with JSON-serialized arguments extracted from child tags.
    """

    def __init__(self, tokenizer, tool_names: list[str] | None = None) -> None:
        super().__init__(tokenizer)
        self.tool_names = tool_names or []
        self._compile_patterns()

    def _compile_patterns(self):
        if self.tool_names:
            names_pattern = "|".join(regex.escape(n) for n in self.tool_names)
            self.tool_call_regex = regex.compile(
                rf"<({names_pattern})>\s*(.*?)\s*</\1>", regex.DOTALL
            )
        else:
            self.tool_call_regex = regex.compile(
                r"<([A-Za-z_][\w.]*?)>\s*(.*?)\s*</\1>", regex.DOTALL
            )
        self.param_regex = regex.compile(
            r"<([A-Za-z_]\w*)>\s*(.*?)\s*</\1>", regex.DOTALL
        )

    def set_tool_names(self, tool_names: list[str]):
        self.tool_names = tool_names
        self._compile_patterns()

    @rollout_trace_op
    async def extract_tool_calls(self, responses_ids: list[int]) -> tuple[str, list[FunctionCall]]:
        loop = get_event_loop()
        text = await loop.run_in_executor(None, self.tokenizer.decode, responses_ids)

        matches = self.tool_call_regex.findall(text)
        if not matches:
            return text, []

        function_calls = []
        for tool_name, inner_content in matches:
            try:
                params = {}
                for param_name, param_value in self.param_regex.findall(inner_content):
                    params[param_name] = param_value.strip()
                function_calls.append(
                    FunctionCall(
                        name=tool_name,
                        arguments=json.dumps(params, ensure_ascii=False),
                    )
                )
            except Exception as e:
                logger.error(f"Failed to parse XML tool call for {tool_name}: {e}")

        content = self.tool_call_regex.sub("", text).strip()
        return content, function_calls
