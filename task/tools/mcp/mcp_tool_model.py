from typing import Any

from pydantic import BaseModel


class MCPToolModel(BaseModel):
    name: str
    description: str
    inputSchema: dict[str, Any]

    @classmethod
    def from_mcp_tool(cls, mcp_tool) -> 'MCPToolModel':
        return cls(
            name=mcp_tool.name,
            description=mcp_tool.description,
            inputSchema=mcp_tool.inputSchema
        )
