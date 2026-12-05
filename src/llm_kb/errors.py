"""Errors the tool raises; callers map them to exit codes and MCP errors."""


class LlmKbError(Exception):
    """Base of every error llm-kb raises on purpose."""


class ConfigError(LlmKbError):
    """A configuration file is missing, malformed or unsafe."""


class InvalidQuery(LlmKbError):
    """The caller's query cannot be searched (empty, too long)."""


class PathRefused(LlmKbError):
    """A path is outside the KB, excluded, or denied by policy."""
