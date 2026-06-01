"""
Centralized runtime configuration for the travel agent.

- `DASHSCOPE_API_KEY` is always used for the Amap MCP service.
- `OPENAI_API_KEY` is optional and can be used as the default LLM.
- `DEEPSEEK_API_KEY` is optional and can also be used as the LLM.
- If neither OpenAI nor DeepSeek is configured, the app falls back to DashScope ChatTongyi.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel

load_dotenv()


def _patch_chat_tongyi() -> type:
    """Patch a known streaming tool-call bug in ChatTongyi before use."""
    from langchain_community.chat_models.tongyi import ChatTongyi

    if getattr(ChatTongyi, "_travel_agent_patch_applied", False):
        return ChatTongyi

    def _patched_subtract(self, resp, prev_resp):
        import json

        resp_copy = json.loads(json.dumps(resp))
        message = resp_copy["output"]["choices"][0]["message"]
        prev_message = json.loads(json.dumps(prev_resp))["output"]["choices"][0][
            "message"
        ]

        message["content"] = message["content"].replace(
            prev_message.get("content", "") or "", ""
        )

        if message.get("tool_calls") and prev_message.get("tool_calls"):
            for index, tool_call in enumerate(message["tool_calls"]):
                function = tool_call["function"]
                prev_function = prev_message["tool_calls"][index]["function"]

                if "name" in function and "name" in prev_function:
                    function["name"] = function["name"].replace(prev_function["name"], "")
                if "arguments" in function and "arguments" in prev_function:
                    function["arguments"] = function["arguments"].replace(
                        prev_function["arguments"], ""
                    )

        return resp_copy

    ChatTongyi.subtract_client_response = _patched_subtract
    ChatTongyi._travel_agent_patch_applied = True
    return ChatTongyi


@dataclass
class Config:
    """Global app configuration."""

    dashscope_api_key: str = field(
        default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", "").strip()
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip()
    )
    deepseek_api_key: str = field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", "").strip()
    )
    model_provider: str = field(
        default_factory=lambda: os.getenv("MODEL_PROVIDER", "").strip().lower()
    )

    dashscope_model_name: str = field(
        default_factory=lambda: os.getenv("DASHSCOPE_MODEL", "qwen3-max").strip()
    )
    openai_model_name: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    )
    deepseek_model_name: str = field(
        default_factory=lambda: os.getenv(
            "DEEPSEEK_MODEL", "deepseek-v4-flash"
        ).strip()
    )
    deepseek_base_url: str = field(
        default_factory=lambda: os.getenv(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
        ).strip()
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("MODEL_TEMPERATURE", "0.7"))
    )

    mcp_transport: str = "http"
    mcp_url: str = "https://dashscope.aliyuncs.com/api/v1/mcps/amap-maps/mcp"

    tool_domains: dict[str, list[str]] = field(
        default_factory=lambda: {
            "poi": ["maps_text_search", "maps_search_detail"],
            "weather": ["maps_weather"],
            "route": [
                "maps_direction_walking_by_address",
                "maps_direction_driving_by_address",
                "maps_direction_transit_integrated_by_address",
            ],
        }
    )

    def __post_init__(self):
        if not self.dashscope_api_key:
            raise ValueError("Please set DASHSCOPE_API_KEY for the Amap MCP service.")

        if self.model_provider and self.model_provider not in {
            "openai",
            "deepseek",
            "dashscope",
        }:
            raise ValueError(
                "MODEL_PROVIDER must be one of 'openai', 'deepseek', or 'dashscope'."
            )

        if not self.model_provider:
            if self.openai_api_key:
                self.model_provider = "openai"
            elif self.deepseek_api_key:
                self.model_provider = "deepseek"
            else:
                self.model_provider = "dashscope"

        if self.model_provider == "openai" and not self.openai_api_key:
            raise ValueError(
                "MODEL_PROVIDER=openai requires OPENAI_API_KEY to be configured."
            )
        if self.model_provider == "deepseek" and not self.deepseek_api_key:
            raise ValueError(
                "MODEL_PROVIDER=deepseek requires DEEPSEEK_API_KEY to be configured."
            )

    def create_llm(self) -> BaseChatModel:
        """Create the configured chat model."""
        if self.model_provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=self.openai_model_name,
                api_key=self.openai_api_key,
                temperature=self.temperature,
                streaming=True,
            )

        if self.model_provider == "deepseek":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=self.deepseek_model_name,
                api_key=self.deepseek_api_key,
                base_url=self.deepseek_base_url,
                temperature=self.temperature,
                streaming=True,
            )

        ChatTongyi = _patch_chat_tongyi()
        return ChatTongyi(
            model=self.dashscope_model_name,
            api_key=self.dashscope_api_key,
            temperature=self.temperature,
            streaming=True,
        )


CONFIG = Config()
