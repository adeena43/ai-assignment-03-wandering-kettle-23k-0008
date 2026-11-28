"""Part D: error-handling demo. The application validates and executes every tool call."""
import asyncio
import subprocess

from mcp import ClientSession
from mcp.client.stdio import stdio_client

from react_agent import SERVER, execute_tool


class BrokenSession:
    """Stands in for a crashed MCP server, to show that tool failures become observations."""
    async def call_tool(self, name, args):
        raise RuntimeError("simulated server crash")


CASES = [
    ("unknown tool name", "delete_everything", {"x": 1}),
    ("malformed JSON arguments", "search", '{"query": "flat white"'),
    ("missing required argument", "search", {"top_k": 2}),
    ("unknown argument", "search", {"query": "wifi", "colour": "red"}),
    ("wrong type for top_k", "search", {"query": "wifi", "top_k": "many"}),
    ("empty query", "search", {"query": "   "}),
    ("document that does not exist", "get_document", {"name": "menu.pdf"}),
    ("valid call (for comparison)", "search", {"query": "wifi password", "top_k": 1}),
]


async def main():
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            by_name = {t.name: t for t in tools}

            for label, name, args in CASES:
                obs = await execute_tool(session, by_name, name, args)
                print("\n" + "-" * 70)
                print("CASE  :", label)
                print("CALL  :", name, args)
                print("RESULT:", " ".join(obs.split())[:220])

            obs = await execute_tool(BrokenSession(), by_name, "search", {"query": "wifi"})
            print("\n" + "-" * 70)
            print("CASE  : tool crashes while running (simulated)")
            print("CALL  : search {'query': 'wifi'}")
            print("RESULT:", obs)


if __name__ == "__main__":
    asyncio.run(main())
