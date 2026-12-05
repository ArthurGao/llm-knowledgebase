"""Errors the tool raises; callers map them to exit codes and MCP errors."""


class LlmKbError(Exception):
    """Base of every error llm-kb raises on purpose."""


class ConfigError(LlmKbError):
    """A configuration file is missing, malformed or unsafe."""


class InvalidQuery(LlmKbError):
    """The caller's query cannot be searched (empty, too long)."""


class PathRefused(LlmKbError):
    """A path is outside the KB, excluded, or denied by policy."""


class IndexBusy(LlmKbError):
    """Another llm-kb process holds the index (only one process opens it, design §5)."""


class ServeUnavailable(LlmKbError):
    """`llm-kb serve` could not be reached or did not answer."""


class WriteRefused(LlmKbError):
    """A write's content or target state is refused (text not found once, file exists or changed,
    too large, a secret); path policy refusals are PathRefused."""


class ServeCallFailed(LlmKbError):
    """`serve` took a tool call and then failed to answer: the call may have run, so it is not
    repeated against the files."""
