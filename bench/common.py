"""Settings every bench client shares, so both engines see byte-identical requests."""

# Qwen4 defaults to thinking mode (reasoning_effort="high"). Benchmarks and the GSM8K gate run with thinking off:
# the card says enable_thinking=False == reasoning_effort "off". vLLM's recipe says the API-level value is "none",
# not "off", so we use the chat-template switch, which both engines pass through to the template unchanged.
NO_THINK = {"enable_thinking": False}
