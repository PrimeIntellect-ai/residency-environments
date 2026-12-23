"""Starting databases for each task and the destination rows a correct migration leaves.

The expected rows are computed here in Python from the task's contract, not by running the reference SQL.
- fresh: an empty destination.
- lookalikes: source rows that repeat another row's values under a different key.
- resume: a destination that a previous run already partly filled, with stale values and rows the migration must
  leave alone.
- mixed: lookalikes and resume together.
"""

FIXTURES = ("fresh", "lookalikes", "resume", "mixed")


def order_lines(base: int, lookalikes: bool, resume: bool) -> tuple[dict, list]:
    orders = [(base,), (base + 1,)]
    legacy = [
        (base + 11, base, "pen", 2, 300, 75),
        (base + 12, base + 1, "pad", 1, 150, None),
    ]
    if lookalikes:
        legacy.append((base + 13, *legacy[0][1:]))
    expected = [(key, order, sku, qty * unit - (fee or 0)) for key, order, sku, qty, unit, fee in legacy]
    existing = expected[:1] if resume else []
    if resume:
        retained = (base + 99, base, "existing", 72)
        expected.append(retained)
        existing.append(retained)
    return {"orders": orders, "legacy": legacy, "lines": existing}, expected


def account_balances(base: int, lookalikes: bool, resume: bool) -> tuple[dict, list]:
    accounts = [(base, 85), (base + 1, 42)]
    events = [(1, base, 70), (2, base, -13)]
    if lookalikes:
        events.append((3, base, 70))
    expected = [
        (key, opening + sum(delta for _, account, delta in events if account == key)) for key, opening in accounts
    ]
    existing = [(base, 22)] if resume else []
    return {"accounts": accounts, "adjustments": events, "balances": existing}, expected


def invoice_fees(base: int, lookalikes: bool, resume: bool) -> tuple[dict, list]:
    invoices = [(base, 400, 40), (base + 1, 10, None)]
    if lookalikes:
        invoices.extend([(base + 2, 400, 40), (base + 3, 0, 0)])
    existing = [(base, 100, 1), (base + 1, 99, 0)] if resume else []
    flags = {key: reviewed for key, _, reviewed in existing}
    expected = [(key, paid - (fee or 0), flags.get(key, 0)) for key, paid, fee in invoices]
    return {"invoices": invoices, "invoice_net": existing}, expected


def warehouse_stock(base: int, lookalikes: bool, resume: bool) -> tuple[dict, list]:
    sku = f"item{base}"
    legacy = [("north", sku, 11), ("south", "tape", 0)]
    existing = []
    if lookalikes:
        legacy.append(("east", sku, 4))
        existing.append(("west", sku, 33))
    if resume:
        existing.extend([("north", sku, 18), ("east", "paper", 24)])
    inventory = {(site, item): units for site, item, units in existing + legacy}
    expected = [(site, item, units) for (site, item), units in inventory.items()]
    return {"legacy_stock": legacy, "stock": existing}, expected


GENERATORS = {
    "order_lines": order_lines,
    "account_balances": account_balances,
    "invoice_fees": invoice_fees,
    "warehouse_stock": warehouse_stock,
}


def make_fixture(task: str, fixture: str) -> tuple[dict, list]:
    """The initial rows per table, and the expected destination rows, for one task and fixture."""
    index = FIXTURES.index(fixture)
    return GENERATORS[task](
        100 * (index + 1),
        lookalikes=fixture in ("lookalikes", "mixed"),
        resume=fixture in ("resume", "mixed"),
    )
