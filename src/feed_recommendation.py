"""
feed_recommendation.py
-----------------------
Converts an estimated body weight + body condition score (BCS) into a
practical daily feed recommendation.

This is a SIMPLIFIED, transparent heuristic based on general dry-matter-
intake (DMI) guidance (~2.5-3% of body weight/day for maintenance),
adjusted up or down depending on how far the animal's BCS is from the
ideal midpoint (3.0 on a 1-5 scale). It is meant as a practical starting
point for a demo/competition, NOT a substitute for formal NRC/ICAR
feeding standard tables — see README for notes on upgrading this.
"""


def recommend_feed(weight_kg: float, bcs: float, config: dict) -> dict:
    """
    Returns a dict with recommended daily dry matter intake (kg) and a
    short human-readable note explaining the adjustment.
    """
    fr_cfg = config["feed_recommendation"]
    base_pct = fr_cfg["base_dmi_pct_of_bw"] / 100.0
    ideal_bcs = fr_cfg["ideal_bcs"]
    adj_per_point = fr_cfg["dmi_adjustment_per_bcs_point"]

    base_dmi_kg = weight_kg * base_pct

    bcs_deviation = bcs - ideal_bcs
    # Underweight (low BCS) -> increase ration. Overweight (high BCS) -> decrease.
    adjustment_factor = 1 - (bcs_deviation * adj_per_point)
    adjustment_factor = max(0.5, min(1.5, adjustment_factor))  # sanity clamp

    recommended_dmi_kg = round(base_dmi_kg * adjustment_factor, 2)

    if bcs_deviation <= -0.5:
        note = "Below ideal condition — ration increased to support weight gain."
    elif bcs_deviation >= 0.5:
        note = "Above ideal condition — ration reduced to avoid overfeeding."
    else:
        note = "Near ideal condition — maintenance-level ration."

    return {
        "estimated_weight_kg": round(weight_kg, 1),
        "estimated_bcs": round(bcs, 2),
        "base_dmi_kg_per_day": round(base_dmi_kg, 2),
        "recommended_dmi_kg_per_day": recommended_dmi_kg,
        "note": note,
    }
