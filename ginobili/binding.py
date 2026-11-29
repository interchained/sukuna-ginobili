"""Cryptographic base-model binding for expert packs.

A pack is trained against ONE exact base model. Geometry (layer
count, hidden size) cannot distinguish two revisions of the same
architecture, so every pack carries a cryptographic fingerprint of
the base it was trained against, and the pack loader verifies that
fingerprint against the base actually in hand before attaching
anything. Verification is FAIL CLOSED: a pack with no fingerprint,
a fingerprint that cannot be recomputed from what the loader was
given, or a fingerprint that does not match is refused. There is
no override flag, config option, or environment variable that
skips the check.

Two fingerprint algorithms exist, recorded per pack in the
manifest field ``base_fingerprint_algorithm``:

``sha256-frozen-params-v1``
    SHA-256 over the frozen (non-bank) parameters of a live grafted
    model — see :func:`ginobili.model.base_weights_hash`. This is
    the fingerprint the PyTorch loader recomputes at load time.

``sha256-base-files-v1``
    SHA-256 over the base model's files on disk, computed by
    :func:`fingerprint_base_dir`: ``config.json`` first, then every
    safetensors shard in canonical order (the shard names listed in
    ``model.safetensors.index.json``, sorted; otherwise every
    ``*.safetensors`` file in the directory, sorted by name). For
    each file the hash absorbs the file's base name, its byte
    length, and its full contents, streamed in chunks so an 8B base
    never has to sit in memory. This is the fingerprint a
    file-based loader (the llama.cpp sidecar path) can recompute
    against the original base artifact.

Both are deterministic: the same base always produces the same
fingerprint, and changing any base weight, the config, a dtype, or
a shape changes it. Digests from the two algorithms are NOT
comparable with each other; the algorithm tag travels with the
fingerprint so a verifier always knows which one to recompute.
"""
import hashlib
import json
import os

ALGO_FROZEN_PARAMS = "sha256-frozen-params-v1"
ALGO_BASE_FILES = "sha256-base-files-v1"

_CHUNK = 8 * 1024 * 1024


class BaseBindingError(ValueError):
    """A pack's base-model binding is absent, unverifiable, or
    mismatched. Subclasses ValueError so existing refusal handling
    (``pytest.raises(ValueError)``, caller try/except) keeps working."""


def _absorb_file(h, path, arcname):
    size = os.path.getsize(path)
    h.update(arcname.encode("utf-8"))
    h.update(b"\x00")
    h.update(str(size).encode("ascii"))
    h.update(b"\x00")
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_CHUNK)
            if not chunk:
                break
            h.update(chunk)


def _shard_names(base_dir):
    """Canonical safetensors shard order for a base model directory."""
    index_path = os.path.join(base_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)
        names = sorted(set(index.get("weight_map", {}).values()))
        if names:
            return names
    return sorted(n for n in os.listdir(base_dir)
                  if n.endswith(".safetensors"))


def fingerprint_base_dir(base_dir) -> str:
    """SHA-256 fingerprint of a base model directory (see module
    docstring, ``sha256-base-files-v1``). Raises BaseBindingError
    when the directory cannot be fingerprinted (no config.json, no
    safetensors shards, or a shard listed in the index is missing):
    an unfingerprintable base cannot be bound, and that must be a
    loud failure, never a silent skip."""
    config_path = os.path.join(base_dir, "config.json")
    if not os.path.isfile(config_path):
        raise BaseBindingError(
            f"cannot fingerprint base at {base_dir}: no config.json")
    names = _shard_names(base_dir)
    if not names:
        raise BaseBindingError(
            f"cannot fingerprint base at {base_dir}: no safetensors shards")
    h = hashlib.sha256()
    _absorb_file(h, config_path, "config.json")
    for name in names:
        path = os.path.join(base_dir, name)
        if not os.path.isfile(path):
            raise BaseBindingError(
                f"cannot fingerprint base at {base_dir}: shard {name} "
                f"listed in the index is missing")
        _absorb_file(h, path, name)
    return h.hexdigest()


def manifest_binding(manifest):
    """Return (fingerprint, algorithm) recorded in a pack manifest,
    or (None, None) when the pack carries no binding.

    Packs written before the binding fields existed carry only
    ``base_weights_hash``; that field was always a frozen-params
    fingerprint, so it is read as one. A pack with neither field is
    unbound."""
    fp = manifest.get("base_fingerprint")
    if fp:
        return fp, manifest.get("base_fingerprint_algorithm")
    legacy = manifest.get("base_weights_hash")
    if legacy:
        return legacy, ALGO_FROZEN_PARAMS
    return None, None


def verify_pack_binding(manifest, model=None, base_dir=None):
    """Verify a pack manifest's binding against the base in hand.

    Exactly one of ``model`` (a live grafted model, for the
    frozen-params algorithm) or ``base_dir`` (a base model
    directory, for the base-files algorithm) is used, chosen by the
    algorithm the pack was stamped with. Returns the verified
    fingerprint. Raises BaseBindingError — fail closed — when the
    pack carries no fingerprint, when the fingerprint's algorithm
    is unknown, when the evidence needed to recompute it was not
    supplied, or when the recomputed fingerprint differs.
    """
    from .model import base_weights_hash

    stored, algo = manifest_binding(manifest)
    if not stored:
        raise BaseBindingError(
            "pack carries no base-model fingerprint; refusing to "
            "load an unbound pack (fail closed: absent evidence is "
            "not a pass)")
    if algo == ALGO_FROZEN_PARAMS:
        if model is None:
            raise BaseBindingError(
                "pack is bound by a frozen-params fingerprint but "
                "no model was supplied to verify it against")
        actual = base_weights_hash(model)
        evidence = "the loaded model's frozen weights"
    elif algo == ALGO_BASE_FILES:
        if base_dir is None:
            raise BaseBindingError(
                "pack is bound by a base-files fingerprint; pass "
                "base_dir=<base model directory> so it can be "
                "verified (fail closed: unverifiable is refused)")
        actual = fingerprint_base_dir(base_dir)
        evidence = f"the base files at {base_dir}"
    else:
        raise BaseBindingError(
            f"pack carries unknown base fingerprint algorithm "
            f"{algo!r}; refusing to load (fail closed)")
    if actual != stored:
        raise BaseBindingError(
            f"pack is bound to base fingerprint {stored} "
            f"({algo}), but {evidence} fingerprint to {actual}; "
            f"refusing to attach a pack to a different base")
    return stored
