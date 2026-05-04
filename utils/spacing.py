def spacing_to_name(spacing):
    """
    turn a spacing triplet into a stable metric/log path component.
    used anywhere spacing values need to become wandb-friendly names.
    """
    return "x".join(str(float(x)).replace(".", "p") for x in spacing)
