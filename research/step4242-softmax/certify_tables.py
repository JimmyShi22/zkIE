"""Certify the Q20 EXP tables using decimal correctly-rounded enclosures."""
import decimal
import hashlib
import json
import os
from pathlib import Path
import struct


def certify(bits, directory):
    path = directory / f"exp-q{bits}-q20.i64le"
    data = path.read_bytes()
    count = (16 << bits) + 1
    if len(data) != 8 * count:
        raise ValueError(f"q{bits}: incorrect byte count")
    table = struct.unpack(f"<{count}q", data)
    expctx = decimal.Context(prec=80, rounding=decimal.ROUND_HALF_EVEN)
    mulctx = decimal.Context(prec=120, rounding=decimal.ROUND_HALF_EVEN)
    scale = decimal.Decimal(1 << 20)
    denominator = decimal.Decimal(1 << bits)
    for i, actual in enumerate(table):
        argument = decimal.Decimal(i - (16 << bits)) / denominator
        center = expctx.exp(argument)
        lo = mulctx.multiply(expctx.next_minus(center), scale)
        hi = mulctx.multiply(expctx.next_plus(center), scale)
        a = int(lo.to_integral_value(rounding=decimal.ROUND_HALF_EVEN))
        b = int(hi.to_integral_value(rounding=decimal.ROUND_HALF_EVEN))
        if a != b or actual != a:
            raise ValueError(f"q{bits}: ambiguous or wrong entry {i}: {actual} vs [{a},{b}]")
    return {"fraction_bits": bits, "entries": count,
            "sha256": hashlib.sha256(data).hexdigest(),
            "method": "80-digit correctly-rounded Decimal.exp, adjacent Decimal enclosure, exact 120-digit scaling"}


if __name__ == "__main__":
    directory = Path(os.environ["ZKIE_SOFTMAX_NUMERIC"])
    print(json.dumps([certify(bits, directory) for bits in (10, 12, 14)], indent=2))
