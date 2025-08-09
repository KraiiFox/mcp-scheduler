import asyncio
import json
import logging
from typing import Any, Dict, List

from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MCPManager:
    """
    Manages MCP server interactions in a stateless, just-in-time manner.
    A new connection is made for each tool call.
    """
    def __init__(self, server_configs: Dict[str, Any]):
        self._server_configs = server_configs

    async def discover_all_tools(self) -> Dict[str, List[types.Tool]]:
        """
        Connects to each configured server one-by-one to get a list of its tools.
        """
        all_discovered_tools = {}
        logging.info("Starting tool discovery across all configured servers...")
        for name, config in self._server_configs.items():
            try:
                params = StdioServerParameters(
                    command=config['command'],
                    args=config['args'],
                    env=config.get('env'),
                    cwd=config.get('cwd')
                )
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools_response = await session.list_tools()
                        all_discovered_tools[name] = tools_response.tools
                        logging.info(f"Discovered {len(tools_response.tools)} tools on server '{name}'.")
            except Exception as e:
                logging.error(f"Could not discover tools from server '{name}': {e}")
                all_discovered_tools[name] = []
        return all_discovered_tools

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        Finds the correct server, establishes a short-lived connection,
        executes the tool call, and disconnects.
        """
        target_server_config = None
        target_server_name = None

        # Find the server that provides the requested tool
        for name, config in self._server_configs.items():
            try:
                params = StdioServerParameters(
                    command=config['command'],
                    args=config['args'],
                    env=config.get('env'),
                    cwd=config.get('cwd')
                )
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools_response = await session.list_tools()
                        if any(tool.name == tool_name for tool in tools_response.tools):
                            target_server_name = name
                            target_server_config = config
                            logging.info(f"Found tool '{tool_name}' on server '{target_server_name}'.")
                            break
            except Exception:
                # This server might be down or misconfigured, just try the next one
                continue

        if not target_server_name:
            raise ValueError(f"Tool '{tool_name}' not found in any configured and connectable server.")

        # Establish a new connection to the target server to make the call
        logging.info(f"Executing tool '{tool_name}' on server '{target_server_name}'...")
        params = StdioServerParameters(
            command=target_server_config['command'],
            args=target_server_config['args'],
            env=target_server_config.get('env'),
            cwd=target_server_config.get('cwd')
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)

                if result.isError:
                    error_text = next((c.text for c in result.content if hasattr(c, 'text')), 'Unknown error')
                    raise Exception(f"Tool execution failed: {error_text}")

                if result.structuredContent:
                    return json.dumps(result.structuredContent)

                if result.content:
                    text_parts = [c.text for c in result.content if hasattr(c, 'text')]
                    return " ".join(text_parts)

                return "Tool executed but returned no content."