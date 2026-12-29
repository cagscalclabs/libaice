"""Host-only PromptEx experiment. No CE file wrapper, model or production key."""
from dataclasses import dataclass
import re
import struct

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from policy import State, complete, normalize

# Versioned test envelope. Name, kind and payload length are all authenticated.
_HEADER = struct.Struct("<4s8sBH")
_MAGIC = b"LAP1"
_EDU, _DEV = 0, 1
_MAX_BYTES = 60 * 1024  # engineering target including signature


def _name(name):
    if type(name) is not str or not re.fullmatch("[A-Za-z][A-Za-z0-9]{0,7}", name):
        raise ValueError("invalid pack name")
    return name.encode("ascii").ljust(8, b"\0")


def _message(name, kind, data):
    return _HEADER.pack(_MAGIC, _name(name), kind, len(data)) + data


def educational(name):
    """Empty model fixture delegates to the core policy."""
    return _message(name, _EDU, b"")


def _check_pair(question, answer):
    normalize(question)
    if not 1 <= len(answer) <= 127 or any(c < 32 or c > 126 for c in answer):
        raise ValueError("invalid developer reply")


def developer(name, question, answer, signing_key):
    """One exact reviewed Q/A fixture to demonstrate the signed policy override."""
    _check_pair(question, answer)
    message = _message(name, _DEV, question + b"\0" + answer)
    return message + signing_key.sign(message)


@dataclass(frozen=True)
class _Pack:
    name: str
    raw: bytes
    pair: tuple | None


def _load(name, raw, key):
    if type(raw) is not bytes or not _HEADER.size <= len(raw) <= _MAX_BYTES:
        raise ValueError("bad pack size")
    magic, stored, kind, length = _HEADER.unpack_from(raw)
    if magic != _MAGIC or stored != _name(name):
        raise ValueError("incompatible pack")
    if kind == _EDU and raw == educational(name):
        return _Pack(name, raw, None)
    end = _HEADER.size + length
    if kind != _DEV or len(raw) != end + 64:
        raise ValueError("invalid pack layout")
    try:
        key.verify(raw[end:], raw[:end])
    except InvalidSignature as exc:
        raise ValueError("untrusted developer pack") from exc
    question, answer = raw[_HEADER.size:end].split(b"\0", 1)
    _check_pair(question, answer)
    return _Pack(name, raw, (question, answer))


class Session:
    def __init__(self, appvars, trusted_public_bytes):
        # Host harness supplies the build-time trust anchor, never the pack.
        self._key = Ed25519PublicKey.from_public_bytes(trusted_public_bytes)
        self._appvars = appvars
        self._cache = None
        self.state = State()

    def prompt(self, text, capacity=128):
        reply, self.state = complete(text, self.state, capacity)
        return reply

    def prompt_ex(self, text, pack_name, capacity=128):
        normalize(text)
        _name(pack_name)
        raw = self._appvars.get(pack_name)
        pack = self._cache
        # Compare immutable contents, including the bound name, on every call.
        if pack is None or pack.name != pack_name or type(raw) is not bytes or raw != pack.raw:
            pack = _load(pack_name, raw, self._key)
        if pack.pair is not None and text == pack.pair[0]:
            reply = pack.pair[1] + b"\0"
            if type(capacity) is not int or not len(reply) <= capacity <= 0xFFFFFF:
                raise ValueError("invalid capacity")
        else:
            reply = self.prompt(text, capacity)
        self._cache = pack
        return reply
