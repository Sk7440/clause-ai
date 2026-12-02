from langchain.mcp import MCPAdapter
import asyncio

SERVER ={"mcpservers": {"postgres": {
    "command": "uvx",
    "arg": ["postgres-mcp@0.3.0"],
    "env": "",
    }}}

async def main() -> None:
    pass

if __name__ == "__main__":
    asyncio.run(main())