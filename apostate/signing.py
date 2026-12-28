"""Dependency-free Ed25519, for manifests that must prove origin in public.

The plan signature shipped in 5.8.1 was HMAC: it proves a manifest came from
someone holding the shared secret, which is fine between two parties and useless
for a published artifact. Verifying a public artifact must not require the
signer's secret, so this module implements Ed25519 (RFC 8032) directly.

It is deliberately small and auditable rather than clever: extended coordinates,
the standard addition and doubling formulas, and a literal transcription of the
RFC's signing and verification equations. It is not constant-time — Python
integer arithmetic never is — so it belongs on manifests and audit receipts, not
on long-lived session tokens.

Keys are 32 bytes, accepted as raw bytes or 64 hex characters in a file. The
public key is derived from the seed and is the only half a verifier needs.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

__all__ = [
    "ed25519_public_key",
    "ed25519_sign",
    "ed25519_verify",
    "load_private_key",
    "load_public_key",
]

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493

_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _recover_x(y: int, sign: int) -> int:
    """The x coordinate for ``y`` with the requested low bit; raises if none."""
    if y >= _P:
        raise ValueError("point is not on the curve")
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if x2 == 0:
        if sign:
            raise ValueError("point is not on the curve")
        return 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = x * _I % _P
    if (x * x - x2) % _P != 0:
        raise ValueError("point is not on the curve")
    if (x & 1) != sign:
        x = _P - x
    return x


_BY = 4 * pow(5, _P - 2, _P) % _P
_BX = _recover_x(_BY, 0)
_B = (_BX, _BY, 1, _BX * _BY % _P)


def _add(
    left: tuple[int, int, int, int], right: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    """Extended-coordinate point addition (add-2008-hwcd-3)."""
    x1, y1, z1, t1 = left
    x2, y2, z2, t2 = right
    a = (y1 - x1) * (y2 - x2) % _P
    b = (y1 + x1) * (y2 + x2) % _P
    c = t1 * 2 * _D * t2 % _P
    d = z1 * 2 * z2 % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _double(point: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Extended-coordinate point doubling (dbl-2008-hwcd)."""
    x1, y1, z1, _ = point
    a = x1 * x1 % _P
    b = y1 * y1 % _P
    c = 2 * z1 * z1 % _P
    h = (a + b) % _P
    e = (h - (x1 + y1) * (x1 + y1)) % _P
    g = (a - b) % _P
    f = (c + g) % _P
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _multiply(point: tuple[int, int, int, int], scalar: int) -> tuple[int, int, int, int]:
    """Scalar multiplication, fixed-window and branch-uniform in the scalar.

    The textbook double-and-add branches on every scalar bit, which makes the
    time a function of the secret. This walks 64 fixed nibbles instead: four
    doublings per nibble, then one constant-time table select over all sixteen
    precomputed multiples. Every iteration performs the same operations, so the
    instruction sequence does not depend on the scalar.

    Python integer arithmetic is still not constant-time — the interpreter's
    big-integer paths are data-dependent at a finer grain than any Python code
    can control — so this raises the cost of a timing attack rather than
    eliminating it. The module says so where the keys are described.
    """
    table: list[tuple[int, int, int, int]] = [(0, 1, 1, 0), point]
    for _ in range(2, 16):
        table.append(_add(table[-1], point))
    result: tuple[int, int, int, int] = (0, 1, 1, 0)
    for shift in range(252, -1, -4):
        for _ in range(4):
            result = _double(result)
        digit = (scalar >> shift) & 0xF
        selected: tuple[int, int, int, int] = (0, 1, 1, 0)
        for index in range(16):
            selected = _select(selected, table[index], -int(index == digit))
        result = _add(result, selected)
    return result


def _select(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
    mask: int,
) -> tuple[int, int, int, int]:
    """Pick ``right`` when ``mask`` is all ones, ``left`` when it is zero.

    Arithmetic on the coordinates rather than a Python branch, so the choice is
    uniform with respect to the digit being selected.
    """
    return (
        (left[0] & ~mask) | (right[0] & mask),
        (left[1] & ~mask) | (right[1] & mask),
        (left[2] & ~mask) | (right[2] & mask),
        (left[3] & ~mask) | (right[3] & mask),
    )


def _encode(point: tuple[int, int, int, int]) -> bytes:
    """Compress a point to 32 bytes: y with the low bit of x in the top bit."""
    x, y, z, _ = point
    z_inv = pow(z, _P - 2, _P)
    x = x * z_inv % _P
    y = y * z_inv % _P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _decode(data: bytes) -> tuple[int, int, int, int]:
    """Decompress 32 bytes into a point; raises when they are not one."""
    if len(data) != 32:
        raise ValueError("an encoded point is 32 bytes")
    value = int.from_bytes(data, "little")
    sign = value >> 255
    y = value & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    return (x, y, 1, x * y % _P)


def _clamp(seed: bytes) -> tuple[int, bytes]:
    """The RFC 8032 expansion of a seed into scalar and prefix."""
    digest = hashlib.sha512(seed).digest()
    scalar = int.from_bytes(digest[:32], "little")
    scalar &= (1 << 254) - 8
    scalar |= 1 << 254
    return scalar, digest[32:]


def ed25519_public_key(seed: bytes) -> bytes:
    """Derive the 32-byte public key from a 32-byte seed."""
    if len(seed) != 32:
        raise ValueError("an Ed25519 seed is 32 bytes")
    scalar, _ = _clamp(seed)
    return _encode(_multiply(_B, scalar))


def ed25519_sign(seed: bytes, message: bytes) -> bytes:
    """Sign ``message`` (64 bytes: R || S) with a 32-byte seed."""
    if len(seed) != 32:
        raise ValueError("an Ed25519 seed is 32 bytes")
    scalar, prefix = _clamp(seed)
    public = _encode(_multiply(_B, scalar))
    nonce = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r = _encode(_multiply(_B, nonce))
    challenge = int.from_bytes(hashlib.sha512(r + public + message).digest(), "little") % _L
    s = (nonce + challenge * scalar) % _L
    return r + s.to_bytes(32, "little")


def ed25519_verify(public: bytes, message: bytes, signature: bytes) -> bool:
    """Whether ``signature`` is valid for ``message`` under ``public``."""
    if len(public) != 32 or len(signature) != 64:
        return False
    try:
        point = _decode(public)
        r = _decode(signature[:32])
    except ValueError:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    challenge = (
        int.from_bytes(hashlib.sha512(signature[:32] + public + message).digest(), "little") % _L
    )
    return _encode(_multiply(_B, s)) == _encode(_add(r, _multiply(point, challenge)))


def _read_key(path: Path | str, *, what: str) -> bytes:
    """Read a 32-byte key, hex or raw, with a clear error when it is neither."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"no {what} at {source}")
    body = source.read_bytes()
    stripped = body.strip()
    if len(stripped) == 64:
        try:
            return bytes.fromhex(stripped.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            pass
    if len(body) == 32:
        return body
    raise ValueError(
        f"{source} is neither 32 raw bytes nor 64 hex characters, so it is not an Ed25519 {what}"
    )


def load_private_key(path: Path | str) -> bytes:
    """Read a 32-byte Ed25519 seed (hex or raw)."""
    return _read_key(path, what="private key")


def load_public_key(path: Path | str) -> bytes:
    """Read a 32-byte Ed25519 public key (hex or raw)."""
    return _read_key(path, what="public key")
