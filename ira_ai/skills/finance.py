"""Money maths for an Indian user — deterministic, so it is testable and cannot hallucinate.

Every number here is computed, never recalled. The slabs are DATA with a source and a date,
because tax rules change every February and a hardcoded rate is a bug waiting for a budget.

Verified 2026-11-01 against two primary sources:
  * PIB press release, Union Budget 2025-26 (2025-02-01) — new-regime slabs and the ₹12 lakh /
    ₹12.75 lakh salaried nil-tax limit.
  * incometaxindia.gov.in "Tax rates" — AY 2026-27 slab table, 87A rebate ₹60,000 up to
    ₹12,00,000, 4% health-and-education cess, surcharge 10/15/25%.

NOT MODELLED, and said plainly rather than approximated: marginal relief on the 87A boundary
and on surcharge, capital-gains special rates, and every deduction the new regime disallows.
So this is a planning estimate, not a filing. It says so in its own output.
"""
from __future__ import annotations

import math

from .base import SkillSpec, fmt_inr

#: (upper_bound, rate) — the last bound is None (open-ended).
NEW_REGIME_FY2025_26 = (
    (400_000, 0.00), (800_000, 0.05), (1_200_000, 0.10), (1_600_000, 0.15),
    (2_000_000, 0.20), (2_400_000, 0.25), (None, 0.30),
)
STD_DEDUCTION_SALARIED = 75_000
REBATE_87A_LIMIT = 1_200_000
REBATE_87A_MAX = 60_000
CESS = 0.04
SLAB_SOURCE = "PIB Budget 2025-26 (2025-02-01); incometaxindia.gov.in, AY 2026-27"


def slab_tax(taxable: float, slabs=NEW_REGIME_FY2025_26) -> float:
    """Tax before rebate, surcharge and cess."""
    tax, prev = 0.0, 0.0
    for bound, rate in slabs:
        hi = taxable if bound is None else min(taxable, bound)
        if hi > prev:
            tax += (hi - prev) * rate
        prev = bound if bound is not None else prev
        if bound is not None and taxable <= bound:
            break
    return tax


def surcharge(tax: float, total_income: float) -> float:
    if total_income > 20_000_000:
        return tax * 0.25
    if total_income > 10_000_000:
        return tax * 0.15
    if total_income > 5_000_000:
        return tax * 0.10
    return 0.0


def income_tax_new_regime(gross: float, salaried: bool = True) -> dict:
    taxable = max(0.0, gross - (STD_DEDUCTION_SALARIED if salaried else 0.0))
    base = slab_tax(taxable)
    rebate = min(base, REBATE_87A_MAX) if taxable <= REBATE_87A_LIMIT else 0.0
    after = max(0.0, base - rebate)
    sc = surcharge(after, gross)
    cess = (after + sc) * CESS
    total = after + sc + cess
    return {"gross": gross, "taxable": taxable, "slab_tax": round(base),
            "rebate_87a": round(rebate), "surcharge": round(sc), "cess": round(cess),
            "total_tax": round(total), "effective_rate": round(total / gross * 100, 2) if gross else 0.0,
            "slabs": SLAB_SOURCE}


def sip_future_value(monthly: float, annual_rate_pct: float, years: float) -> dict:
    """Monthly SIP, compounded monthly, contribution at the START of each month."""
    r = annual_rate_pct / 100 / 12
    n = int(round(years * 12))
    if r == 0:
        fv = monthly * n
    else:
        fv = monthly * (((1 + r) ** n - 1) / r) * (1 + r)
    invested = monthly * n
    return {"future_value": round(fv), "invested": round(invested),
            "gain": round(fv - invested), "months": n}


def lumpsum_future_value(amount: float, annual_rate_pct: float, years: float) -> dict:
    fv = amount * (1 + annual_rate_pct / 100) ** years
    return {"future_value": round(fv), "invested": round(amount), "gain": round(fv - amount)}


def emi(principal: float, annual_rate_pct: float, years: float) -> dict:
    r = annual_rate_pct / 100 / 12
    n = int(round(years * 12))
    if r == 0:
        pay = principal / n
    else:
        pay = principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
    total = pay * n
    return {"emi": round(pay), "months": n, "total_paid": round(total),
            "total_interest": round(total - principal)}


def emergency_fund(monthly_expenses: float, months: int = 6) -> dict:
    return {"target": round(monthly_expenses * months), "months": months,
            "monthly_to_build_in_12m": round(monthly_expenses * months / 12)}


def _infer_op(message: str) -> str:
    """A person types "what is my tax on 15 lakh", not {"op": "tax"}. Inferring the operation is
    part of the skill, not the caller's job."""
    m = message.lower()
    if any(w in m for w in ("tax", "regime", "itr")):
        return "tax"
    if "emi" in m or "loan" in m:
        return "emi"
    if "sip" in m or "monthly" in m:
        return "sip"
    if "emergency" in m:
        return "emergency"
    return ""


def _amount(message: str) -> float:
    """Pull the first rupee figure out of a sentence: 15 lakh -> 1,500,000; 12,00,000 -> 1,200,000."""
    import re
    m = message.lower().replace(",", "")
    hit = re.search(r"(\d+(?:\.\d+)?)\s*(crore|cr|lakh|lac|l)?", m)
    if not hit:
        return 0.0
    n = float(hit.group(1))
    unit = (hit.group(2) or "").strip()
    if unit in ("crore", "cr"):
        n *= 10_000_000
    elif unit in ("lakh", "lac", "l"):
        n *= 100_000
    return n


def _handler(payload: dict) -> str:
    op = (payload.get("op") or "").lower() or _infer_op(payload.get("message", ""))
    if op == "tax":
        gross = float(payload.get("gross") or _amount(payload.get("message", "")) or 0.0)
        if gross <= 0:
            return "finance: give me a figure — e.g. 'tax on 15 lakh'."
        r = income_tax_new_regime(gross, bool(payload.get("salaried", True)))
        payload["gross"] = gross
        return (f"New regime, FY 2025-26: gross {fmt_inr(r['gross'])}, taxable {fmt_inr(r['taxable'])}, "
                f"tax {fmt_inr(r['total_tax'])} ({r['effective_rate']}% effective). "
                f"Slab tax {fmt_inr(r['slab_tax'])}, 87A rebate {fmt_inr(r['rebate_87a'])}, "
                f"cess {fmt_inr(r['cess'])}. Estimate only — marginal relief and deductions not modelled.")
    if op == "sip":
        r = sip_future_value(float(payload["monthly"]), float(payload["rate"]), float(payload["years"]))
        return (f"{fmt_inr(payload['monthly'])}/month at {payload['rate']}% for {payload['years']}y "
                f"→ {fmt_inr(r['future_value'])} (invested {fmt_inr(r['invested'])}, "
                f"gain {fmt_inr(r['gain'])}).")
    if op == "emi":
        r = emi(float(payload["principal"]), float(payload["rate"]), float(payload["years"]))
        return (f"EMI {fmt_inr(r['emi'])}/month for {r['months']} months; "
                f"total {fmt_inr(r['total_paid'])}, interest {fmt_inr(r['total_interest'])}.")
    return "finance: tell me which one — tax, sip, emi."


def _postcondition(out: str) -> bool:
    return out.startswith("New regime") or out.startswith("EMI") or "→" in out


def _selftest():
    res = []
    # Slab boundaries, checked against the published table.
    res.append(("4L taxable is nil", abs(slab_tax(400_000)) < 1))
    res.append(("8L taxable = 20,000", abs(slab_tax(800_000) - 20_000) < 1))
    res.append(("12L taxable = 60,000", abs(slab_tax(1_200_000) - 60_000) < 1))
    res.append(("24L taxable = 300,000", abs(slab_tax(2_400_000) - 300_000) < 1))
    # The headline the budget promised: nil tax at 12L taxable, and at 12.75L for a salaried filer.
    res.append(("nil tax at 12L taxable", income_tax_new_regime(1_275_000, True)["total_tax"] == 0))
    res.append(("tax above 12.75L is not nil", income_tax_new_regime(1_400_000, True)["total_tax"] > 0))
    # Monotonic: more income never means less tax.
    seq = [income_tax_new_regime(x)["total_tax"] for x in range(0, 3_000_001, 100_000)]
    res.append(("tax is monotonic in income", all(b >= a for a, b in zip(seq, seq[1:]))))
    # SIP: a 10-year 12% SIP of 10k/month is ~23.2L (standard annuity-due result).
    s = sip_future_value(10_000, 12, 10)
    res.append(("SIP 10k/12%/10y ≈ 23.2L", abs(s["future_value"] - 2_323_391) < 20_000))
    res.append(("SIP gain = fv - invested", s["gain"] == s["future_value"] - s["invested"]))
    # EMI: 10L at 9% for 10y ≈ 12,668/month.
    e = emi(1_000_000, 9, 10)
    res.append(("EMI 10L/9%/10y ≈ 12,668", abs(e["emi"] - 12_668) < 60))
    res.append(("EMI total = emi x months", abs(e["total_paid"] - e["emi"] * e["months"]) < e["months"]))
    res.append(("emergency fund = 6 months", emergency_fund(40_000)["target"] == 240_000))
    res.append(("postcondition accepts a real answer", _postcondition(_handler({"op": "tax", "gross": 1_500_000}))))
    return res


SKILL = SkillSpec(
    name="finance", version="1.0.0",
    description="Indian money maths: new-regime tax, SIP, lumpsum, EMI, emergency fund.",
    matcher=lambda m: any(w in m.lower() for w in ("tax", "sip", "emi", "emergency fund", "lumpsum")),
    handler=_handler, postcondition=_postcondition, selftest=_selftest,
    tags=("money", "india"),
)
