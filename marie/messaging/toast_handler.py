from marie.messaging.events import EventMessage


class ToastHandler:
    """A destination invoked once per leased messaging delivery attempt."""

    async def deliver_once(self, notification: EventMessage) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        pass
