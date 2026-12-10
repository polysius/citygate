"""How the gas supply plan words each contracted term.

The filing states a term by its label, a value and a unit. The synthetic filing writes these
rows and the reader maps them back to ``SupplyTerms.TERM_NAMES`` keys, so both share this table.
"""

from citygate.core.contracts import SupplyTerms

SUPPLY_PLAN_DOC_ID = "gas-supply-plan"
RESOURCES_SECTION = "Contracted resources"

# term key -> (label as filed, unit as filed)
FILED_TERM_WORDING: dict[str, tuple[str, str]] = {
    "pipeline_capacity_mmcf": ("Firm pipeline transportation capacity", "MMcf"),
    "storage_capacity_mmcf": ("Underground storage working capacity", "MMcf"),
    "peaking_capacity_mmcf": ("LNG peaking supply capacity", "MMcf"),
    "pipeline_min_take_fraction": ("Pipeline minimum take", "fraction of capacity"),
    "storage_injection_fee_per_mcf": ("Storage injection fee", "$/Mcf"),
    "storage_withdrawal_fee_per_mcf": ("Storage withdrawal fee", "$/Mcf"),
    "peaking_price_multiple": ("Peaking gas price multiple", "x citygate price"),
    "peaking_standby_fee_musd": ("Peaking standby fee", "$ million"),
    "unserved_penalty_per_mcf": ("Unserved gas penalty", "$/Mcf"),
    "surplus_resale_fraction": ("Surplus gas resale share", "fraction of citygate price"),
}

if set(FILED_TERM_WORDING) != set(SupplyTerms.TERM_NAMES):
    raise RuntimeError("FILED_TERM_WORDING must cover exactly SupplyTerms.TERM_NAMES")
