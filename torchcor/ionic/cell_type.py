def check_cell_type(cell_type: str) -> str:
    """Return ``cell_type`` if it is "ENDO", "EPI" or "MCELL"; raise ``ValueError`` otherwise."""
    if cell_type not in ["ENDO", "EPI", "MCELL"]:
        raise ValueError(f"cell_type must be 'ENDO', 'EPI' or 'MCELL', got '{cell_type}'")
    return cell_type
