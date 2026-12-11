"""Read optional named component groups alongside the existing individual-ablation shortlist."""

from typing import Any


def _shortlisted_components(spec: dict, n_mlp: int) -> dict[tuple[int, str, int], list[str]]:
    """The components in the spec's "layers" shortlist, in spec layer order and ascending feature index.

    The features to test at a layer are those flagged by ANY condition there (their union). Feature
    indices below n_mlp are MLP neurons; the rest are attention heads (offset by n_mlp).

    Returns:
        {(layer_idx, "mlp" | "head", index within that type): [names of the conditions that flagged it]}.
    """
    singles: dict[tuple[int, str, int], list[str]] = {}
    for layer, conditions in spec.get("layers", {}).items():
        selected: dict[int, list[str]] = {}
        for condition, entry in conditions.items():
            for feature in set(entry["features"]):
                selected.setdefault(feature, []).append(condition)
        for feature, names in sorted(selected.items()):
            kind, index = ("mlp", feature) if feature < n_mlp else ("head", feature - n_mlp)
            singles[int(layer), kind, index] = names
    return singles


def ablation_jobs(spec: dict, n_layers: int, n_mlp: int, n_heads: int) -> list[tuple[dict, dict, dict]]:
    """The ablations a sweep runs: every shortlisted or grouped component on its own, then each group jointly.

    Args:
        spec: The --intervention spec: a "layers" shortlist (written by src/analysis/lasso.py, or built
            by main.py for --intervention all) and/or "groups", {name: [{"layer": int, "type": "mlp" or
            "head", "index": int}, ...]}, the components to ablate together.
        n_layers: The model's number of layers.
        n_mlp: MLP neurons per layer (where the head feature indices start).
        n_heads: Attention heads per layer.

    Returns:
        A list of (entry, mlp_ablation, head_ablation). `entry` is the result record main.py fills in:
        {layer_idx, feature_idx, type, local_idx, conditions} for one component, {group, members} for a
        group. The two dicts are {layer_idx: [indices]}, as build_ablation_hooks takes them.
    """
    if "layers" not in spec and "groups" not in spec:
        raise ValueError("An intervention spec must define layers or groups")
    if spec.get("num_mlp_neurons", n_mlp) != n_mlp:
        raise ValueError("Shortlist MLP width differs from the model")
    singles = _shortlisted_components(spec, n_mlp)
    groups = []
    for name, members in spec.get("groups", {}).items():
        if not name or not members:
            raise ValueError(f"Empty intervention group {name!r}")
        neurons, heads = {}, {}
        for member in members:
            layer, kind, index = member["layer"], member["type"], member["index"]
            bucket = (neurons if kind == "mlp" else heads).setdefault(layer, [])
            if index in bucket:
                raise ValueError(f"Duplicate component in group {name!r}: {member}")
            bucket.append(index)
            singles.setdefault((layer, kind, index), [])
        groups.append(({"group": name, "members": members}, neurons, heads))

    jobs: list[tuple[dict[str, Any], dict, dict]] = []
    for (layer, kind, index), conditions in singles.items():
        if (
            type(layer) is not int
            or type(index) is not int
            or kind not in ("mlp", "head")
            or not 0 <= layer < n_layers
            or not 0 <= index < (n_mlp if kind == "mlp" else n_heads)
        ):
            raise ValueError(f"Invalid component: layer={layer!r}, type={kind!r}, index={index!r}")
        indices = {layer: [index]}
        entry = {
            "layer_idx": layer,
            "feature_idx": index if kind == "mlp" else n_mlp + index,
            "type": kind,
            "local_idx": index,
            # which conditions flagged this feature as important ([] for a component only named in a group)
            "conditions": conditions,
        }
        jobs.append((entry, indices if kind == "mlp" else {}, indices if kind == "head" else {}))
    return jobs + groups
