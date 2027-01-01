"""Shared bounded configuration-instance handling for non-supervised runners."""


def configuration_plan(config, algorithms, *, maximum=32):
    """Expand primary algorithm selections and explicit saved instances."""
    params_by_id = config.get("algorithm_params") or {}
    if not isinstance(params_by_id, dict):
        raise ValueError("algorithm_params must map algorithm IDs to parameter objects.")
    primary = config.get("primary_algorithms", algorithms)
    if not isinstance(primary, list) or any(not isinstance(key, str) or key not in algorithms for key in primary):
        raise ValueError("primary_algorithms must contain only selected algorithm IDs.")
    plan = [{
        "instance_id": algorithm_id,
        "algorithm_id": algorithm_id,
        "label": None,
        "parameters": params_by_id.get(algorithm_id, {}),
    } for algorithm_id in dict.fromkeys(primary)]
    if any(not isinstance(item["parameters"], dict) for item in plan):
        raise ValueError("Algorithm parameters must be objects.")
    instances = config.get("algorithm_instances", [])
    if not isinstance(instances, list) or len(instances) > maximum:
        raise ValueError(f"algorithm_instances must be a list of at most {maximum} additional configurations.")
    seen = {item["instance_id"] for item in plan}
    selected = set(algorithms)
    for item in instances:
        if not isinstance(item, dict):
            raise ValueError("Each algorithm instance must be an object.")
        instance_id = item.get("instance_id")
        algorithm_id = item.get("algorithm_id")
        parameters = item.get("parameters", {})
        label = item.get("label")
        if not isinstance(instance_id, str) or not (instance_id.startswith("cfg_") and 8 <= len(instance_id) <= 68):
            raise ValueError("Each additional configuration needs a stable cfg_ instance_id.")
        if instance_id in seen:
            raise ValueError("Algorithm configuration instance IDs must be unique.")
        if not isinstance(algorithm_id, str) or algorithm_id not in selected:
            raise ValueError("An additional configuration must reference a selected algorithm ID.")
        if not isinstance(parameters, dict):
            raise ValueError(f"Parameters for {algorithm_id} configuration {instance_id} must be an object.")
        if label is not None and (not isinstance(label, str) or len(label.strip()) > 80):
            raise ValueError("Configuration labels must be text of at most 80 characters.")
        seen.add(instance_id)
        plan.append({"instance_id": instance_id, "algorithm_id": algorithm_id,
                     "label": label.strip() if isinstance(label, str) and label.strip() else None,
                     "parameters": parameters})
    if not plan:
        raise ValueError("Select at least one algorithm configuration.")
    return plan


def annotate_configuration(result, item, algorithm_name):
    """Retain the stable estimator ID and attach its independent UI identity."""
    result["configuration_instance_id"] = item["instance_id"]
    result["configuration_label"] = item["label"]
    if item["label"]:
        result["name"] = item["label"]
        result["algorithm_name"] = algorithm_name
    return result
