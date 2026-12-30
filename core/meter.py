"""Counts what model calls use: tokens, dollars and how many calls.

    with counting() as used:         every model call on this thread inside the block is added to the dict `used`

CPU and GPU hours are not counted here: AuCaM charges what a launch claimed times its run time. It cannot see tokens or
dollars, so each model call reports these numbers to it. call_s and local_s, the seconds spent in all calls and in
local ones, are only for the calls between rounds, which run outside AuCaM.
"""
import contextlib
import contextvars

CURRENT = contextvars.ContextVar("mech_llm_meter", default=None)


def blank():
    return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "local_tokens": 0, "cloud_tokens": 0, "usd": 0.0,
            "call_s": 0.0, "local_s": 0.0}


@contextlib.contextmanager
def counting():
    used = blank()
    token = CURRENT.set(used)
    try:
        yield used
    finally:
        CURRENT.reset(token)


def add(**amounts):
    """Add to the counts of the current block, if there is one."""
    used = CURRENT.get()
    if used is not None:
        for k, v in amounts.items():
            used[k] += v
