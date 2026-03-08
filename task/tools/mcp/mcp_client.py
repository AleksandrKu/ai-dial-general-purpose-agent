from typing import Optional, Any

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.types import CallToolResult, TextContent, ReadResourceResult, TextResourceContents, BlobResourceContents
from pydantic import AnyUrl

from task.tools.mcp.mcp_tool_model import MCPToolModel


class MCPClient:
    """Handles MCP server connection and tool execution"""

    def __init__(self, mcp_server_url: str) -> None:
        self.server_url = mcp_server_url
        self.session: Optional[ClientSession] = None
        self._streams_context = None
        self._session_context = None

    @classmethod
    async def create(cls, mcp_server_url: str, timeout: float = 5.0) -> 'MCPClient':
        """Async factory method to create and connect MCPClient"""
        #TODO:
        # 1. Create instance of MCPClient with `cls`
        # 2. Connect to MCP server
        # 3. return created instance
        import asyncio
        instance = cls(mcp_server_url)
        try:
            await asyncio.wait_for(instance.connect(), timeout=timeout)
            return instance
        except (asyncio.TimeoutError, Exception) as e:
            print(f"Failed to connect to MCP server at {mcp_server_url}: {e}")
            raise

    async def connect(self):
        """Connect to MCP server"""
        #TODO:
        # 1. Check if session is present, if yes just return to finsh execution
        # 2. Call `streamablehttp_client` method with `server_url` and set as `self._streams_context`
        # 3. Enter `self._streams_context`, result set as `read_stream, write_stream, _`
        # 4. Create ClientSession with streams from above and set as `self._session_context`
        # 5. Enter `self._session_context` and set as self.session
        # 6. Initialize session and print its result to console
        if self.session:
            return
        
        self._streams_context = streamablehttp_client(self.server_url)
        read_stream, write_stream, _ = await self._streams_context.__aenter__()
        self._session_context = ClientSession(read_stream, write_stream)
        self.session = await self._session_context.__aenter__()
        result = await self.session.initialize()
        print(f"MCP session initialized: {result}")


    async def get_tools(self) -> list[MCPToolModel]:
        """Get available tools from MCP server"""
        #TODO: Get and return MCP tools as list of MCPToolModel
        result = await self.session.list_tools()
        return [MCPToolModel.from_mcp_tool(tool) for tool in result.tools]

    async def call_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        """Call a tool on the MCP server"""
        #TODO: Make tool call and return its result. Do it in proper way (it returns array of content and you need to handle it properly)
        result = await self.session.call_tool(tool_name, tool_args)
        content = result.content
        if len(content) == 1 and isinstance(content[0], TextContent):
            return content[0].text
        return str(content)

    async def get_resource(self, uri: AnyUrl) -> str | bytes:
        """Get specific resource content"""
        #TODO: Get and return resource. Resources can be returned as TextResourceContents and BlobResourceContents, you
        #      need to return resource value (text or blob)
        result = await self.session.read_resource(uri)
        content = result.contents
        if isinstance(content, TextResourceContents):
            return content.text
        elif isinstance(content, BlobResourceContents):
            return content.blob
        return str(content)

    async def close(self):
        """Close connection to MCP server"""
        #TODO:
        # 1. Close `self._session_context`
        # 2. Close `self._streams_context`
        # 3. Set session, _session_context and _streams_context as None
        if self._session_context:
            await self._session_context.__aexit__(None, None, None)
        if self._streams_context:
            await self._streams_context.__aexit__(None, None, None)
        self.session = None
        self._session_context = None
        self._streams_context = None

    async def __aenter__(self):
        """Async context manager entry"""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.close()
        return False

