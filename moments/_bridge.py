"""Runtime lookups into the ``app`` facade without import cycles.

New modules never import ``app`` at module level: while ``app`` is still being
imported it does not exist yet, and after import it re-exports every moved
symbol.  Tests, however, monkeypatch symbols *on* the ``app`` module, so the
moved functions must resolve those names dynamically at call time.  The helper
below returns the current attribute from ``app`` when it is loaded and falls
back to the module-local implementation otherwise.
"""

import sys

_MISSING = object()


def resolve(name, local_default=_MISSING):
    """Return ``app.<name>`` if the app module is loaded and defines it.

    Otherwise return ``local_default`` (which may be a function, class or
    constant).  Raises AttributeError when no fallback was given.
    """
    app = sys.modules.get("app")
    if app is not None:
        value = getattr(app, name, _MISSING)
        if value is not _MISSING:
            return value
    if local_default is _MISSING:
        raise AttributeError("app.%s is not available" % name)
    return local_default


def app_attr(name, default=_MISSING):
    """Strict alias that only looks into ``app`` (fallback optional)."""
    return resolve(name, default)


def estimate_heuristic_weights(*args, **kwargs):
    """Lazy facade to the auto-profile heuristic (monkeypatch-friendly via ``app``)."""
    from moments.scoring import estimate_heuristic_weights as fallback
    return resolve("estimate_heuristic_weights", fallback)(*args, **kwargs)


def detect_content_context(*args, **kwargs):
    """Lazy facade to auto-profile detection (monkeypatch-friendly via ``app``)."""
    from moments.llm_scorer import detect_content_context as fallback
    return resolve("detect_content_context", fallback)(*args, **kwargs)
