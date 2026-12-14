import logging

from marie.logging_core.mdc import MDC


class MDCContextFilter(logging.Filter):
    """This filter adds the MDC to the log record."""

    def __init__(self, name: str = "", **kwargs):
        super(MDCContextFilter, self).__init__(name)
        self.context = kwargs

    def filter(self, record):
        record.__dict__.update(self.context)
        record.__dict__.update(MDC.get_all() or {})
        return True
