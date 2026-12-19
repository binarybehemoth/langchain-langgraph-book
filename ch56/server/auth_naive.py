"""The usual first rules: every caller owns the threads they make."""
from langgraph_sdk import Auth

from auth import who                # the same sign-in as auth.py

auth = Auth()
auth.authenticate(who)


@auth.on
async def own_things(ctx, value):
    mine = {"owner": ctx.user.identity}
    value.setdefault("metadata", {}).update(mine)   # a label
    return mine                                     # a filter
