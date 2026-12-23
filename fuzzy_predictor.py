"""
Fuzzy Logic-Based Heart Disease Prediction System
Compares Mamdani and Sugeno fuzzy inference approaches on UCI Heart Disease features.
"""


def triangular_mf(x: float, a: float, b: float, c: float) -> float:
    """Triangular membership function."""
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def fuzzify_patient(age: float, chol: float, bp: float, max_hr: float) -> dict:
    return {
        "age_high": triangular_mf(age, 45, 65, 85),
        "age_mid": triangular_mf(age, 30, 48, 65),
        "chol_high": triangular_mf(chol, 210, 280, 400),
        "chol_normal": triangular_mf(chol, 120, 185, 240),
        "bp_high": triangular_mf(bp, 130, 160, 200),
        "hr_low": triangular_mf(max_hr, 60, 100, 145),
    }


def mamdani_predict(age: float, chol: float, bp: float, max_hr: float) -> float:
    """Centroid defuzzification over Mamdani rule strengths (0-100 risk score)."""
    f = fuzzify_patient(age, chol, bp, max_hr)
    rule_low = min(f["chol_normal"], 1.0 - f["bp_high"])
    rule_med = max(min(f["age_mid"], f["chol_high"]), min(f["bp_high"], f["age_mid"]))
    rule_high = max(min(f["age_high"], f["chol_high"]), min(f["bp_high"], f["hr_low"]))

    numerator = 0.0
    denominator = 0.0
    for risk in range(0, 101, 2):
        mu_low = min(rule_low, triangular_mf(risk, 0, 20, 45))
        mu_med = min(rule_med, triangular_mf(risk, 30, 50, 75))
        mu_high = min(rule_high, triangular_mf(risk, 60, 85, 100))
        mu = max(mu_low, mu_med, mu_high)
        numerator += risk * mu
        denominator += mu

    return round(numerator / denominator, 2) if denominator else 0.0


def sugeno_predict(age: float, chol: float, bp: float, max_hr: float) -> float:
    """Zero/first-order Sugeno weighted average (0-100 risk score)."""
    f = fuzzify_patient(age, chol, bp, max_hr)
    w1 = min(f["chol_normal"], 1.0 - f["bp_high"])
    w2 = max(min(f["age_mid"], f["chol_high"]), min(f["bp_high"], f["age_mid"]))
    w3 = max(min(f["age_high"], f["chol_high"]), min(f["bp_high"], f["hr_low"]))

    z1 = 20.0
    z2 = 0.35 * age + 0.12 * chol
    z3 = 0.45 * bp + 0.25 * age - 0.15 * max_hr + 12.0

    total_w = w1 + w2 + w3
    if total_w == 0:
        return 0.0
    score = (w1 * z1 + w2 * z2 + w3 * z3) / total_w
    return round(max(0.0, min(100.0, score)), 2)


if __name__ == "__main__":
    sample_patients = [
        {"name": "Patient A (Low Risk)", "age": 34, "chol": 180, "bp": 118, "max_hr": 165},
        {"name": "Patient B (Moderate Risk)", "age": 52, "chol": 245, "bp": 142, "max_hr": 138},
        {"name": "Patient C (High Risk)", "age": 66, "chol": 295, "bp": 168, "max_hr": 105},
    ]

    for p in sample_patients:
        m_score = mamdani_predict(p["age"], p["chol"], p["bp"], p["max_hr"])
        s_score = sugeno_predict(p["age"], p["chol"], p["bp"], p["max_hr"])
        print(f"{p['name']}: Mamdani={m_score}% | Sugeno={s_score}%")
