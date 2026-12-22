"""Measure local Anthropic tool argument conversion, excluding JSON decoding and I/O.

Run with python scripts/benchmark_streaming.py in the installed project environment.
Peak memory counts only Python allocations during a separate pass over the events.
"""

import gc
import statistics
import timeit
import tracemalloc

from vv_llm.chat_clients.stream_event_adapter import adapt_anthropic_stream_event, init_anthropic_stream_state

CHUNK_SIZE = 128


def tool_events(size: int) -> list[dict]:
    prefix, suffix = '{"query":"', '"}'
    arguments = prefix + "x" * (size - len(prefix) - len(suffix)) + suffix
    tool = {"type": "tool_use", "id": "call", "name": "lookup", "input": {}}
    events: list[dict] = [{"type": "content_block_start", "index": 0, "content_block": tool}]
    for offset in range(0, size, CHUNK_SIZE):
        delta = {"type": "input_json_delta", "partial_json": arguments[offset : offset + CHUNK_SIZE]}
        events.append({"type": "content_block_delta", "index": 0, "delta": delta})
    events.append({"type": "content_block_stop", "index": 0})
    return events


def benchmark(size: int) -> None:
    events = tool_events(size)

    def consume() -> None:
        state = init_anthropic_stream_state(capture_raw=False)
        received = 0
        for event in events:
            message = adapt_anthropic_stream_event(event, state)
            if message and message.tool_calls:
                function = message.tool_calls[0].function
                assert function is not None and function.arguments is not None
                received += len(function.arguments)
        assert received == size

    seconds = statistics.median(timeit.repeat(consume, number=1, repeat=3))
    gc.collect()
    tracemalloc.start()
    try:
        consume()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"{size // 1024:>8} KiB  {seconds * 1000:>10.3f} ms  {peak / 1024:>8.2f} KiB")


if __name__ == "__main__":
    print("   Arguments     Median (3)    Peak Python")
    for kib in (128, 512, 1024, 2048):
        benchmark(kib * 1024)
