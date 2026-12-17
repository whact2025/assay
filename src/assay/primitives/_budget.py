# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Exact admission arithmetic for the USD amounts declared by each caller.

Use the decimal spelling of the selected debit, including any admitted upper
bound. This cannot recover precision lost within a declared subtotal. Usage,
pricing evidence and reported costs remain the responsibility of the caller.
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction


def _valid_amount(value: float) -> bool:
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


class InvalidBudgetDebit(ValueError):
    """A capped call returned an unusable amount. Do not retry or aggregate it."""


def validate_debit(amount: float) -> None:
    """Stop before an invalid call can be hidden in a valid-looking subtotal."""

    if not _valid_amount(amount):
        raise InvalidBudgetDebit("budget debit must be a finite non-negative USD amount")


class AdmissionBudget:
    """Track debits separately from the public floating-point cost totals."""

    def __init__(self, limit: float | None) -> None:
        if limit is not None and not _valid_amount(limit):
            raise ValueError("budget_usd must be None or a finite non-negative amount")
        self._limit = None if limit is None else Fraction(str(limit))
        self._spent = Fraction(0)

    def debit(self, amount: float) -> None:
        if self._limit is None:
            return
        validate_debit(amount)
        self._spent += Fraction(str(amount))

    @property
    def exceeded(self) -> bool:
        return self._limit is not None and self._spent > self._limit

    def remaining(self) -> float | None:
        """Project the exact remainder conservatively for the next invocation."""

        if self._limit is None:
            return None
        if self._spent >= self._limit:
            return 0.0
        remainder = self._limit - self._spent
        projected = float(remainder)
        if Fraction(str(projected)) > remainder:
            return math.nextafter(projected, 0.0)
        return projected
