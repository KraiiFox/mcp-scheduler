import asyncio
import json
import logging
from contextlib import AsyncExitStack
from typing import Any, Dict, List, Optional

from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MCPManager:
    """
    Manages long-lived connections to multiple MCP servers,
    performing tool discovery once and routing calls efficiently.
    """
    def __init__(self, server_configs: Dict[str, Any]):
        self._server_configs = server_configs
        self._exit_stack = AsyncExitStack()
        self._sessions: Dict[str, ClientSession] = {}
        # --- CHANGE START: We'll store the full tool objects now ---
        self._tool_definitions: Dict[str, types.Tool] = {}
        # --- CHANGE END ---
        self._tool_to_server_map: Dict[str, str] = {}
        self.is_connected = False

    async def __aenter__(self):
        """Establishes connections to all servers and discovers tools."""
        logging.info("MCPManager entering context. Connecting to servers...")
        for name, config in self._server_configs.items():
            try:
                params = StdioServerParameters(
                    command=config['command'],
                    args=config['args'],
                    env=config.get('env'),
                    cwd=config.get('cwd')
                )
                read, write = await self._exit_stack.enter_async_context(stdio_client(params))
                session = await self._exit_stack.enter_async_context(ClientSession(read, write))

                await session.initialize()
                self._sessions[name] = session
                
                tools_response = await session.list_tools()
                for tool in tools_response.tools:
                    if tool.name in self._tool_to_server_map:
                        logging.warning(
                            f"Tool '{tool.name}' is provided by multiple servers. "
                            f"Using server '{name}', overwriting previous entry."
                        )
                    # --- CHANGE START: Store the tool definition and the server mapping ---
                    self._tool_definitions[tool.name] = tool
                    self._tool_to_server_map[tool.name] = name
                    # --- CHANGE END ---
                
                logging.info(f"Successfully connected to server '{name}' and discovered {len(tools_response.tools)} tools.")

            except Exception as e:
                logging.error(f"Failed to connect or initialize server '{name}': {e}")
        
        self.is_connected = True
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Closes all connections."""
        logging.info("MCPManager exiting context. Closing all connections...")
        await self._exit_stack.aclose()
        self.is_connected = False

    def list_all_tools(self) -> List[str]:
        """Returns a list of all discovered tool names. Fast, local operation."""
        if not self.is_connected:
            raise RuntimeError("Manager is not connected. Use 'async with MCPManager(...)'.")
        return list(self._tool_definitions.keys())

    # --- NEW METHOD START ---
    def get_all_tool_definitions(self) -> List[types.Tool]:
        """Returns the full definitions of all discovered tools. Fast, local operation."""
        if not self.is_connected:
            raise RuntimeError("Manager is not connected. Use 'async with MCPManager(...)'.")
        return list(self._tool_definitions.values())
    # --- NEW METHOD END ---

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Efficiently calls a tool by looking up its server and using the active session."""
        if not self.is_connected:
            raise RuntimeError("Manager is not connected. Use 'async with MCPManager(...)'.")

        server_name = self._tool_to_server_map.get(tool_name)
        if not server_name:
            raise ValueError(f"Tool '{tool_name}' not found on any connected server.")

        session = self._sessions.get(server_name)
        if not session:
            raise RuntimeError(f"Internal error: No active session found for server '{server_name}'.")

        logging.info(f"Executing tool '{tool_name}' on server '{server_name}'...")
        result = await session.call_tool(tool_name, arguments)

        if result.isError:
            error_text = next((c.text for c in result.content if hasattr(c, 'text')), 'Unknown error')
            raise Exception(f"Tool execution failed: {error_text}")

        if result.structuredContent:
            return json.dumps(result.structuredContent)
        
        if result.content:
            text_parts = [c.text for c in result.content if isinstance(c, types.TextContent)]
            return " ".join(text_parts)

        return "Tool executed but returned no content."