import math


def _value_type(value):
    if isinstance(value, bool):
        return "checkbox"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return None


def _matches_type(value, parameter_type):
    if parameter_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if parameter_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if parameter_type == "string":
        return isinstance(value, str)
    if parameter_type == "checkbox":
        return isinstance(value, bool)
    return False


def validate_algorithm_parameters(metadata, parameters, context=None, validate_required=True):
    algorithm_id = metadata.get("id", "unknown")
    algorithm_name = metadata.get("name", algorithm_id)
    prefix = f"{algorithm_name} ({algorithm_id})"
    if not isinstance(parameters, dict):
        raise ValueError(f"{prefix}: parameters must be an object.")

    defaults = metadata.get("default_parameters", {})
    schema = metadata.get("parameter_schema", {})
    system_parameters = metadata.get("system_parameters", {})
    supported = set(defaults) | set(schema) | set(system_parameters)
    for name in sorted(set(parameters) - supported):
        raise ValueError(f"{prefix}: parameter '{name}' is not supported.")

    effective = {**defaults, **parameters}
    required = set(metadata.get("required_parameters", []))
    required.update(
        name for name, definition in schema.items()
        if isinstance(definition, dict) and definition.get("required") is True
    )
    if validate_required:
        missing = sorted(
            name for name in required
            if name not in effective
            or effective[name] is None
            or (isinstance(effective[name], str) and not effective[name].strip())
        )
        if missing:
            raise ValueError(
                f"{prefix}: required parameter(s) missing: {', '.join(missing)}."
            )

    context = context or {}
    definitions = {**system_parameters, **schema}
    for name, value in effective.items():
        definition = definitions.get(name, {})
        parameter_type = definition.get("type") or _value_type(defaults.get(name))
        if not _matches_type(value, parameter_type):
            minimum = definition.get("minimum")
            if parameter_type == "integer" and isinstance(minimum, (int, float)) and minimum >= 1:
                expected = "a positive integer"
            elif (
                parameter_type == "number"
                and minimum == 0
                and definition.get("exclusive_minimum", False)
            ):
                expected = "a finite positive number"
            else:
                expected = parameter_type or "a supported scalar"
            raise ValueError(
                f"{prefix}: parameter '{name}' must be {expected}."
            )

        options = definition.get("options")
        if options is not None and value not in options:
            choices = ", ".join(map(str, options))
            raise ValueError(
                f"{prefix}: parameter '{name}' must be one of: {choices}."
            )

        minimum = definition.get("minimum")
        if minimum is not None:
            exclusive = definition.get("exclusive_minimum", False)
            invalid = value <= minimum if exclusive else value < minimum
            if invalid:
                operator = "greater than" if exclusive else "at least"
                if parameter_type == "integer" and minimum >= 1:
                    raise ValueError(
                        f"{prefix}: parameter '{name}' must be a positive integer (at least {minimum})."
                    )
                if (
                    parameter_type == "number"
                    and minimum == 0
                    and exclusive
                ):
                    raise ValueError(
                        f"{prefix}: parameter '{name}' must be a finite positive number (greater than 0)."
                    )
                raise ValueError(
                    f"{prefix}: parameter '{name}' must be {operator} {minimum}."
                )

        maximum = definition.get("maximum")
        if isinstance(maximum, str):
            maximum = context.get(maximum)
        if maximum is not None:
            exclusive = definition.get("exclusive_maximum", False)
            invalid = value >= maximum if exclusive else value > maximum
            if invalid:
                if isinstance(definition.get("maximum"), str) and definition["maximum"] == "training_samples":
                    raise ValueError(
                        f"{prefix}: parameter '{name}' must not exceed the training sample count ({maximum})."
                    )
                operator = "less than" if exclusive else "at most"
                raise ValueError(
                    f"{prefix}: parameter '{name}' must be {operator} {maximum}."
                )

    return effective
