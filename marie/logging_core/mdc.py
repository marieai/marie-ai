import contextvars
from collections.abc import Iterator
from contextlib import contextmanager

ctx_mdc = contextvars.ContextVar("mdc", default={})


class MDC(object):
    """
    The Mapped Diagnostic Context, or MDC in short, is an instrument for distinguishing interleaved log output from different sources.
    """

    @staticmethod
    @contextmanager
    def request_scope(request_id: str) -> Iterator[None]:
        """Associate records with this request and restore the caller's context on exit."""
        token = ctx_mdc.set({**ctx_mdc.get(), "request_id": request_id})
        try:
            yield
        finally:
            ctx_mdc.reset(token)

    @staticmethod
    def put(key: str, value: object):
        """Put a context value as identified with the key parameter into the current thread's context map."""
        ctx_mdc.set({**ctx_mdc.get(), key: value})

    @staticmethod
    def get(key: str):
        """Get the context identified by the key parameter."""
        d = ctx_mdc.get()
        if key in d:
            return d[key]
        else:
            raise KeyError(f"Key {key} not found in MDC")

    @staticmethod
    def remove(key: str):
        """Remove the context identified by the key parameter."""
        d = ctx_mdc.get().copy()
        if key in d:
            del d[key]
        ctx_mdc.set(d)

    @staticmethod
    def clear():
        """Remove all values from the MDC."""
        ctx_mdc.set({})

    @staticmethod
    def get_all() -> dict:
        """
        Get all the context values as a dictionary.
        :return: A dictionary containing all the context values.
        """
        ctx = contextvars.copy_context()
        return ctx.get(ctx_mdc)
