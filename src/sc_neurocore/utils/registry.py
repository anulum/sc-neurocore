# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Component registry for user-defined neurons, synapses,

"""Component registry for user-defined neurons, synapses, and layers.

Usage::

    from sc_neurocore.utils.registry import registry

    @registry.register("neuron", "MyLIF")
    class MyLIF:
        ...

    cls = registry.get("neuron", "MyLIF")
    print(registry.list("neuron"))
"""

from __future__ import annotations

from collections.abc import Callable
import importlib


class ComponentRegistry:
    """Component registry with namespaces.

    It holds no lock: register components from one thread.
    """

    def __init__(self) -> None:
        self._store: dict[str, dict[str, type]] = {}
        self._lazy_modules: dict[str, str] = {
            "adapter": "sc_neurocore.adapters.holonomic",
        }

    def _ensure_namespace_loaded(self, namespace: str) -> None:
        """Load namespace-side registration modules on first access."""
        if self._store.get(namespace):
            return
        module_name = self._lazy_modules.get(namespace)
        if module_name is not None:
            importlib.import_module(module_name)

    def register(self, namespace: str, name: str | None = None) -> Callable[[type], type]:
        """Return a decorator that registers a class under *namespace*/*name*.

        If *name* is ``None``, ``cls.__name__`` is used.
        """

        def decorator(cls: type) -> type:
            key = name or cls.__name__
            ns = self._store.setdefault(namespace, {})
            if key in ns:
                raise KeyError(f"{namespace}/{key} already registered")
            ns[key] = cls
            return cls

        return decorator

    def get(self, namespace: str, name: str) -> type:
        """Retrieve a registered class. Raises ``KeyError`` if missing."""
        self._ensure_namespace_loaded(namespace)
        try:
            return self._store[namespace][name]
        except KeyError:
            raise KeyError(f"{namespace}/{name} not registered") from None

    def list(self, namespace: str) -> list[str]:
        """Return sorted names in *namespace*."""
        self._ensure_namespace_loaded(namespace)
        return sorted(self._store.get(namespace, {}))

    def namespaces(self) -> list[str]:  # type: ignore[valid-type]
        """Return all registered namespaces."""
        return sorted(self._store)

    def clear(self, namespace: str | None = None) -> None:
        """Remove all entries (or just one namespace)."""
        if namespace is None:
            self._store.clear()
        else:
            self._store.pop(namespace, None)


registry = ComponentRegistry()
