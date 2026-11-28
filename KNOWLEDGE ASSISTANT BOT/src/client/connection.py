"""
How every client in this project starts the MCP server.

The SDK launches the server as a child process and talks to it over
stdin/stdout. We reuse the current Python interpreter (sys.executable) so it
works the same on Windows, macOS, Linux and inside Docker.
"""

import os
import subprocess
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = StdioServerParameters(
    command=sys.executable,
    args=["-m", "server.main"],
    env=dict(os.environ),
)


@asynccontextmanager
async def mcp_session():
    """Start the server, run the initialize handshake, yield a ready session."""
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session
