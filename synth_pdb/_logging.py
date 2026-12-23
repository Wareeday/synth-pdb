"""Helpers for lazy log argument formatting."""


class DefaultFormat:
    """Defer format(value) for scalars such as NumPy floats, where str() may differ."""

    __slots__ = ("_value",)

    def __init__(self, value: object) -> None:
        self._value = value

    def __str__(self) -> str:
        return format(self._value)
