"""Conversion of method settings to C++, shared by all kinds of methods.

``gfo.InertiaSettings``, ``gfo.LearningSettings`` and ``gfo.MultiSwarmSettings``
are dataclasses with the field ``method`` and one field per parameter. Their C++
counterparts have the same names.
"""

from dataclasses import fields
from typing import TypeVar

from gfo import _pso

CppSettings = TypeVar(
    "CppSettings",
    _pso.InertiaSettings,
    _pso.LearningSettings,
    _pso.MultiSwarmSettings,
)


def build_cpp_settings(
    kind: str, settings: object, cpp_class: type[CppSettings]
) -> CppSettings:
    """Copy the settings of a method to the C++ settings.

    Only types and the method name are checked here. The C++ optimizer checks
    the values and fills in the defaults when the run starts.

    Inputs
    ------
    kind : str
        Kind of the method for the error messages, such as ``"inertia"``.
    settings : dataclass
        The method and its parameters. Parameters that are None are not set.
    cpp_class : type
        C++ class of the settings.

    Returns
    -------
    cpp_class
        The same settings for the C++ engine.

    Raises
    ------
    TypeError
        If the method is not a name, or a parameter is not a number.
    ValueError
        If there is no method with this name.
    """
    if not isinstance(settings.method, str):
        raise TypeError(f"The {kind} method must be a name, got {settings.method!r}")
    cpp_settings = cpp_class(settings.method)
    for field in fields(settings):
        value = getattr(settings, field.name)
        if field.name == "method" or value is None:
            continue
        if isinstance(value, str):
            raise TypeError(
                f"The {kind} parameter {field.name} must be a number, got {value!r}"
            )
        setattr(cpp_settings, field.name, float(value))
    return cpp_settings
