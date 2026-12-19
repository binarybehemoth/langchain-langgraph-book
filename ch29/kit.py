"""Two helpers of Chapter 29: text for the stand-in, and stop."""
from langchain.agents.middleware import AgentMiddleware


class AsText(AgentMiddleware):
    """Join the text blocks of a tool result into one string."""

    async def awrap_tool_call(self, request, handler):
        result = await handler(request)
        if isinstance(getattr(result, "content", None), list):
            return result.model_copy(
                update={"content": result.text})
        return result


async def stop(adapter) -> None:
    """Stop the stdio servers that the adapter's clients run."""
    client = adapter.client               # a Client or a group
    members = getattr(client, "clients", {"": client})
    for member in members.values():
        await member.close()
