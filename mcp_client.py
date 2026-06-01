"""
MCP client manager for the DashScope-hosted Amap Maps service.
"""

from __future__ import annotations

import httpx
from langchain_core.tools.base import ToolException
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from config import CONFIG


class McpServiceUnavailableError(RuntimeError):
    """Raised when the upstream Amap MCP service cannot serve requests."""


class McpClientManager:
    """Singleton manager for the shared Amap Maps MCP connection."""

    _instance: "McpClientManager | None" = None

    def __new__(cls) -> "McpClientManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._client: MultiServerMCPClient | None = None
        self._tools_cache: dict[str, list[BaseTool]] = {}
        self._access_validated = False
        self._initialized = True

    async def _get_client(self) -> MultiServerMCPClient:
        if self._client is None:
            self._client = MultiServerMCPClient(
                {
                    "amap-server": {
                        "transport": CONFIG.mcp_transport,
                        "url": CONFIG.mcp_url,
                        "headers": {
                            "Authorization": f"Bearer {CONFIG.dashscope_api_key}"
                        },
                    }
                }
            )
        return self._client

    async def get_all_tools(self) -> list[BaseTool]:
        if "all" not in self._tools_cache:
            client = await self._get_client()
            try:
                self._tools_cache["all"] = await client.get_tools()
            except Exception as exc:
                raise self._translate_tool_loading_error(exc) from exc
        return self._tools_cache["all"]

    async def get_tools_for(self, domain: str) -> list[BaseTool]:
        all_tools = await self.get_all_tools()
        target_names = set(CONFIG.tool_domains.get(domain, []))
        return [tool for tool in all_tools if tool.name in target_names]

    async def validate_access(self) -> None:
        if self._access_validated:
            return

        poi_tools = await self.get_tools_for("poi")
        text_search_tool = next(
            (tool for tool in poi_tools if tool.name == "maps_text_search"),
            None,
        )
        if text_search_tool is None:
            raise McpServiceUnavailableError(
                "Amap Maps MCP did not expose the expected search tool."
            )

        try:
            await text_search_tool.ainvoke({"keywords": "咖啡", "city": "北京"})
        except ToolException as exc:
            raise self._translate_tool_call_error(exc) from exc

        self._access_validated = True

    async def close(self):
        self._client = None
        self._tools_cache.clear()
        self._access_validated = False

    @classmethod
    def reset(cls):
        cls._instance = None

    def _translate_tool_loading_error(self, exc: Exception) -> Exception:
        http_error = self._find_http_status_error(exc)
        if http_error is None:
            return exc

        status_code = http_error.response.status_code
        if status_code >= 500:
            return McpServiceUnavailableError(
                "Amap Maps MCP is temporarily unavailable on DashScope "
                f"(HTTP {status_code}). Please retry in a moment."
            )

        return McpServiceUnavailableError(
            "Failed to connect to Amap Maps MCP on DashScope "
            f"(HTTP {status_code}). Please verify DASHSCOPE_API_KEY and service access."
        )

    def _translate_tool_call_error(self, exc: ToolException) -> McpServiceUnavailableError:
        message = str(exc)
        if "INVALID_USER_KEY" in message:
            return McpServiceUnavailableError(
                "Amap Maps MCP rejected the current key with INVALID_USER_KEY. "
                "Please re-open Amap Maps MCP in DashScope and verify DASHSCOPE_API_KEY."
            )

        return McpServiceUnavailableError(
            f"Amap Maps MCP tool call failed: {message}"
        )

    def _find_http_status_error(
        self, exc: BaseException
    ) -> httpx.HTTPStatusError | None:
        if isinstance(exc, httpx.HTTPStatusError):
            return exc

        for sub_exc in getattr(exc, "exceptions", ()):
            found = self._find_http_status_error(sub_exc)
            if found is not None:
                return found

        cause = getattr(exc, "__cause__", None)
        if cause is not None:
            return self._find_http_status_error(cause)

        context = getattr(exc, "__context__", None)
        if context is not None:
            return self._find_http_status_error(context)

        return None
