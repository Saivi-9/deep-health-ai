"""
Clinical Cardiology EHR Feature Engineering & Multi-Modal Triage Fusion
-----------------------------------------------------------------------
Derives 20 deterministic physiological & cardiovascular stress biomarkers
(11 raw EHR attributes + 9 domain-specific interactions) with zero population leakage,
plus multimodal cardiopulmonary triage fusion across EHR + CXR + ECG.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

RAW_CLINICAL_FEATURES: List[str] = [
    "age",
    "sex",
    "chest_pain_type",
    "resting_bp",
    "cholesterol",
    "fasting_bs",
    "resting_ecg",
    "max_hr",
    "exercise_angina",
    "oldpeak",
    "st_slope",
]

ENGINEERED_CLINICAL_FEATURES: List[str] = [
    "estimated_max_hr_pct",
    "rate_pressure_product",
    "age_x_oldpeak",
    "st_severity_index",
    "metabolic_risk_count",
    "angina_pain_interaction",
    "cholesterol_to_age",
    "cardiac_ischemia_burden",
    "chronotropic_incompetence_flag",
]

CLINICAL_FEATURE_NAMES: List[str] = RAW_CLINICAL_FEATURES + ENGINEERED_CLINICAL_FEATURES


def engineer_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies row-wise deterministic clinical feature engineering without computing
    dataset-wide statistics (preserving NaNs for leak-free fold SimpleImputer).
    """
    out = df[RAW_CLINICAL_FEATURES].copy()
    for col in RAW_CLINICAL_FEATURES:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    age_safe = out["age"].clip(lower=18.0)
    predicted_max = (220.0 - age_safe).clip(lower=60.0)
    out["estimated_max_hr_pct"] = (out["max_hr"] / predicted_max).astype(np.float32)

    # Preserve NaN when resting_bp or max_hr is missing so training-fold imputer handles it
    out["rate_pressure_product"] = ((out["resting_bp"] * out["max_hr"]) / 1000.0).astype(np.float32)

    oldpeak_pos = out["oldpeak"].clip(lower=0.0)
    out["age_x_oldpeak"] = (age_safe * oldpeak_pos).astype(np.float32)
    out["st_severity_index"] = ((oldpeak_pos + 0.5) * (1.0 + out["exercise_angina"].fillna(0.0))).astype(np.float32)

    bp_high = (out["resting_bp"] >= 140.0).astype(float)
    chol_high = (out["cholesterol"] >= 240.0).astype(float)
    fbs_high = (out["fasting_bs"] == 1.0).astype(float)
    out["metabolic_risk_count"] = (bp_high + chol_high + fbs_high).astype(np.float32)

    out["angina_pain_interaction"] = (out["exercise_angina"] * out["chest_pain_type"]).astype(np.float32)
    out["cholesterol_to_age"] = (out["cholesterol"] / age_safe).astype(np.float32)

    ischemia_score = (
        (oldpeak_pos > 1.0).astype(float)
        + (out["st_slope"] != 1).astype(float)
        + (out["chest_pain_type"] == 4).astype(float)
    )
    out["cardiac_ischemia_burden"] = ischemia_score.astype(np.float32)
    out["chronotropic_incompetence_flag"] = ((out["max_hr"] < (0.80 * predicted_max)).astype(float)).astype(np.float32)

    return out[CLINICAL_FEATURE_NAMES]


def compute_multimodal_triage_score(
    ehr_cad_probability: float,
    patient: Dict[str, Any],
    cxr_pneumonia_probability: Optional[float] = None,
    ecg_is_anomaly: Optional[bool] = None,
    ecg_reconstruction_mse: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Combines calibrated EHR coronary risk probability with optional Chest X-Ray & ECG findings
    into an actionable cardiopulmonary acuity index and factor breakdown.
    """
    fused = float(np.clip(ehr_cad_probability, 0.0, 1.0))
    modifiers: List[str] = []

    if cxr_pneumonia_probability is not None:
        if cxr_pneumonia_probability >= 0.65:
            fused = float(min(0.99, fused + 0.10 * cxr_pneumonia_probability))
            modifiers.append(f"Concomitant alveolar consolidation (+{cxr_pneumonia_probability*100:.0f}% CXR confidence)")
        else:
            modifiers.append(f"Chest radiograph clear ({(1-cxr_pneumonia_probability)*100:.0f}% normal parenchyma)")

    if ecg_is_anomaly is not None:
        if ecg_is_anomaly:
            fused = float(min(0.99, fused + 0.12))
            mse_txt = f" (MSE={ecg_reconstruction_mse:.4f})" if ecg_reconstruction_mse is not None else ""
            modifiers.append(f"Active ECG arrhythmia / ectopic conduction abnormality{mse_txt}")
        else:
            modifiers.append("Lead-II ECG within normal sinus manifold")

    # Key clinical driver explanations
    drivers: List[Dict[str, Any]] = []
    if float(patient.get("oldpeak", 0.0) or 0.0) >= 1.5:
        drivers.append({"factor": "Exercise ST Depression (Oldpeak)", "value": f"{patient['oldpeak']} mm", "impact": "HIGH"})
    if int(patient.get("exercise_angina", 0) or 0) == 1:
        drivers.append({"factor": "Exercise-Induced Angina", "value": "Present", "impact": "HIGH"})
    if int(patient.get("chest_pain_type", 1) or 1) == 4:
        drivers.append({"factor": "Asymptomatic / Atypical Ischemic Chest Pain", "value": "Type 4", "impact": "MODERATE"})
    if float(patient.get("max_hr", 150) or 150) < 120:
        drivers.append({"factor": "Chronotropic Reserve Limitation", "value": f"{patient['max_hr']} bpm", "impact": "MODERATE"})
    if float(patient.get("resting_bp", 120) or 120) >= 140:
        drivers.append({"factor": "Resting Arterial Hypertension", "value": f"{patient['resting_bp']} mmHg", "impact": "MODERATE"})
    if float(patient.get("cholesterol", 200) or 200) >= 240:
        drivers.append({"factor": "Hyperlipidemia (Serum Cholesterol)", "value": f"{patient['cholesterol']} mg/dL", "impact": "MODERATE"})
    if not drivers:
        drivers.append({"factor": "Hemodynamic & Metabolic Profile", "value": "Within reference bounds", "impact": "LOW"})

    if fused >= 0.78:
        tier = "CRITICAL - STAT CARDIOLOGY / ICU TELEMETRY"
        urgency = "Immediate"
    elif fused >= 0.55:
        tier = "HIGH - PRIORITY CARDIOLOGY WORKUP"
        urgency = "Urgent (< 4h)"
    elif fused >= 0.35:
        tier = "MODERATE - OUTPATIENT STRESS ECHO / HOLTER"
        urgency = "Scheduled (24-72h)"
    else:
        tier = "LOW RISK - ROUTINE PRIMARY CARE"
        urgency = "Routine"

    return {
        "fused_risk_score": round(fused, 4),
        "triage_tier": tier,
        "recommended_urgency": urgency,
        "multimodal_modifiers": modifiers,
        "clinical_risk_drivers": drivers,
    }


def audit_patient_biomarkers(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Audits a patient EHR dictionary against cardiology clinical thresholds,
    returning flagged out-of-range biomarkers and 9 engineered physiological features.
    """
    raw_row = {col: patient.get(col, 0) for col in RAW_CLINICAL_FEATURES}
    df_in = pd.DataFrame([raw_row])
    X_feat = engineer_clinical_features(df_in)
    engineered = {
        k: round(float(X_feat[k].iloc[0]), 4)
        for k in X_feat.columns
        if k not in RAW_CLINICAL_FEATURES
    }

    resting_bp = float(patient.get("resting_bp", 120) or 120)
    cholesterol = float(patient.get("cholesterol", 190) or 190)
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    max_hr = float(patient.get("max_hr", 150) or 150)
    oldpeak = float(patient.get("oldpeak", 0.0) or 0.0)
    ca = int(patient.get("ca", 0) or 0)
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)

    flags: List[Dict[str, Any]] = []
    if resting_bp >= 140:
        flags.append({
            "feature": "resting_bp",
            "value": resting_bp,
            "severity": "CRITICAL" if resting_bp >= 160 else "ELEVATED",
            "finding": "Stage 2 systolic hypertension (>= 140 mmHg)",
        })
    elif resting_bp > 120:
        flags.append({
            "feature": "resting_bp",
            "value": resting_bp,
            "severity": "BORDERLINE",
            "finding": "Elevated resting blood pressure (121-139 mmHg)",
        })

    if cholesterol >= 240:
        flags.append({
            "feature": "cholesterol",
            "value": cholesterol,
            "severity": "ELEVATED",
            "finding": "Hypercholesterolemia (>= 240 mg/dL)",
        })
    elif cholesterol > 200:
        flags.append({
            "feature": "cholesterol",
            "value": cholesterol,
            "severity": "BORDERLINE",
            "finding": "Borderline high total cholesterol (201-239 mg/dL)",
        })

    if fasting_bs == 1:
        flags.append({
            "feature": "fasting_bs",
            "value": fasting_bs,
            "severity": "ELEVATED",
            "finding": "Fasting blood glucose > 120 mg/dL",
        })

    if max_hr < 120:
        flags.append({
            "feature": "max_hr",
            "value": max_hr,
            "severity": "ELEVATED",
            "finding": "Chronotropic incompetence (peak HR < 120 bpm)",
        })

    if oldpeak >= 1.5:
        flags.append({
            "feature": "oldpeak",
            "value": oldpeak,
            "severity": "CRITICAL" if oldpeak >= 2.5 else "ELEVATED",
            "finding": "Significant exercise-induced ST depression (>= 1.5 mV)",
        })

    if ca >= 1:
        flags.append({
            "feature": "ca",
            "value": ca,
            "severity": "CRITICAL" if ca >= 2 else "ELEVATED",
            "finding": f"Fluoroscopic coronary vessel involvement ({ca} major vessels)",
        })

    if exercise_angina == 1:
        flags.append({
            "feature": "exercise_angina",
            "value": exercise_angina,
            "severity": "ELEVATED",
            "finding": "Positive exercise-induced angina pectoris",
        })

    overall_status = "NORMAL"
    if any(f["severity"] == "CRITICAL" for f in flags):
        overall_status = "CRITICAL_FINDINGS"
    elif any(f["severity"] == "ELEVATED" for f in flags):
        overall_status = "ELEVATED_FINDINGS"
    elif flags:
        overall_status = "BORDERLINE_FINDINGS"

    return {
        "overall_audit_status": overall_status,
        "abnormal_biomarker_count": len(flags),
        "flagged_biomarkers": flags,
        "engineered_biomarkers": engineered,
        "hemodynamic_indices": compute_hemodynamic_shock_index(patient),
    }


def compute_hemodynamic_shock_index(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes Shock Index (HR / SBP), Age-Adjusted Shock Index (Age * SI),
    and Rate-Pressure Product (SBP * HR / 1000) to quantify myocardial oxygen demand.
    """
    age = float(patient.get("age", 50) or 50)
    resting_bp = max(float(patient.get("resting_bp", 120) or 120), 1.0)
    max_hr = float(patient.get("max_hr", 150) or 150)

    shock_index = round(max_hr / resting_bp, 4)
    age_shock_index = round(age * shock_index, 2)
    rpp = round((resting_bp * max_hr) / 1000.0, 2)

    if rpp >= 22.0 or age_shock_index >= 75.0:
        stability = "CRITICAL_MYOCARDIAL_DEMAND"
    elif rpp >= 18.0 or age_shock_index >= 55.0:
        stability = "ELEVATED_HEMODYNAMIC_STRESS"
    else:
        stability = "HEMODYNAMICALLY_STABLE"

    return {
        "shock_index": shock_index,
        "age_adjusted_shock_index": age_shock_index,
        "rate_pressure_product_k": rpp,
        "hemodynamic_stability": stability,
    }


def compute_cardiovascular_risk_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes an integrated cardiovascular risk stratification profile including
    estimated vascular age, atherogenic metabolic burden, myocardial ischemic burden,
    and actionable secondary-prevention targets.
    """
    age = float(patient.get("age", 50) or 50)
    resting_bp = float(patient.get("resting_bp", 120) or 120)
    cholesterol = float(patient.get("cholesterol", 190) or 190)
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    max_hr = float(patient.get("max_hr", 150) or 150)
    oldpeak = float(patient.get("oldpeak", 0.0) or 0.0)
    ca = int(patient.get("ca", 0) or 0)
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)

    bp_penalty = max(0.0, (resting_bp - 120.0) * 0.25)
    lipid_penalty = max(0.0, (cholesterol - 200.0) * 0.12)
    glycemic_penalty = 4.5 if fasting_bs == 1 else 0.0
    ischemic_penalty = oldpeak * 3.0 + ca * 4.0 + (3.5 if exercise_angina == 1 else 0.0)

    estimated_vascular_age = round(age + bp_penalty + lipid_penalty + glycemic_penalty + ischemic_penalty, 1)
    vascular_age_delta = round(estimated_vascular_age - age, 1)

    predicted_max_hr = max(220.0 - age, 100.0)
    chronotropic_reserve_pct = round((max_hr / predicted_max_hr) * 100.0, 1)

    recommendations: List[str] = []
    if resting_bp >= 130:
        recommendations.append("Titrate antihypertensive regimen toward < 120/80 mmHg systolic target.")
    if cholesterol >= 200:
        recommendations.append("Evaluate high-intensity statin therapy and lipid panel fractionation.")
    if fasting_bs == 1:
        recommendations.append("Order HbA1c and initiate glycemic control protocol.")
    if oldpeak >= 1.0 or exercise_angina == 1 or ca >= 1:
        recommendations.append("Schedule stress myocardial perfusion imaging or coronary CT angiography.")
    if not recommendations:
        recommendations.append("Maintain preventive aerobic conditioning and annual lipid/BP surveillance.")

    if vascular_age_delta >= 15.0 or ca >= 2 or oldpeak >= 2.0:
        risk_category = "VERY_HIGH_CARDIOVASCULAR_RISK"
    elif vascular_age_delta >= 7.0 or resting_bp >= 140 or cholesterol >= 240:
        risk_category = "ELEVATED_CARDIOVASCULAR_RISK"
    else:
        risk_category = "LOW_TO_MODERATE_RISK"

    return {
        "chronological_age": int(round(age)),
        "estimated_vascular_age": estimated_vascular_age,
        "vascular_age_acceleration_years": vascular_age_delta,
        "chronotropic_reserve_pct": chronotropic_reserve_pct,
        "risk_category": risk_category,
        "preventive_recommendations": recommendations,
    }


def compute_coronary_ischemic_burden(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes an integrated coronary ischemic burden score and Duke Treadmill Score
    approximation from exercise ST depression (oldpeak), ST slope, exercise angina,
    fluoroscopic coronary vessel involvement (ca), and chest pain acuity.
    """
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    st_slope = int(patient.get("st_slope", 1) or 1)
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    ca = max(0, int(patient.get("ca", 0) or 0))
    chest_pain_type = int(patient.get("chest_pain_type", 0) or 0)
    max_hr = float(patient.get("max_hr", 150) or 150)

    # Approximate exercise tolerance duration (minutes) from peak HR and angina status
    estimated_exercise_minutes = round(max(3.0, min(12.0, (max_hr - 90.0) / 10.0 - (1.5 if exercise_angina == 1 else 0.0))), 2)
    angina_index = 2 if (exercise_angina == 1 and oldpeak >= 1.5) else (1 if exercise_angina == 1 else 0)
    duke_treadmill_score = round(estimated_exercise_minutes - (5.0 * oldpeak) - (4.0 * angina_index), 2)

    slope_weight = 1.4 if st_slope >= 2 else (1.15 if st_slope == 1 else 0.85)
    ischemic_burden_index = round(
        oldpeak * 2.5 * slope_weight
        + ca * 3.0
        + (2.5 if exercise_angina == 1 else 0.0)
        + (1.2 if chest_pain_type >= 2 else 0.0),
        2,
    )

    if duke_treadmill_score <= -11.0 or ischemic_burden_index >= 10.0 or ca >= 2:
        severity_tier = "SEVERE_MYOCARDIAL_ISCHEMIA"
        workup = "Urgent invasive coronary angiography or stress myocardial perfusion imaging."
    elif duke_treadmill_score < 5.0 or ischemic_burden_index >= 4.5 or ca == 1:
        severity_tier = "MODERATE_ISCHEMIC_BURDEN"
        workup = "Coronary CT angiography (CCTA) and anti-ischemic beta-blocker/statin optimization."
    else:
        severity_tier = "LOW_ISCHEMIC_RISK"
        workup = "Routine outpatient cardiology follow-up and primary lifestyle prevention."

    return {
        "duke_treadmill_score": duke_treadmill_score,
        "estimated_exercise_minutes": estimated_exercise_minutes,
        "angina_index": angina_index,
        "ischemic_burden_index": ischemic_burden_index,
        "fluoroscopic_vessels_involved": ca,
        "ischemia_severity_tier": severity_tier,
        "recommended_workup": workup,
    }


def compute_cardiometabolic_syndrome_index(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes a cardiometabolic syndrome risk index from systolic blood pressure,
    total cholesterol, fasting glycemic status, age, and coronary reserve markers.
    """
    age = float(patient.get("age", 50) or 50)
    resting_bp = float(patient.get("resting_bp", 120) or 120)
    cholesterol = float(patient.get("cholesterol", 190) or 190)
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    max_hr = float(patient.get("max_hr", 150) or 150)

    risk_factors = 0
    if resting_bp >= 130.0:
        risk_factors += 1
    if cholesterol >= 200.0:
        risk_factors += 1
    if fasting_bs == 1:
        risk_factors += 1
    if max_hr < 130.0:
        risk_factors += 1

    atherogenic_ratio_est = round(cholesterol / 45.0, 2)
    bp_excess = max(0.0, (resting_bp - 120.0) / 10.0)
    chol_excess = max(0.0, (cholesterol - 180.0) / 25.0)
    glycemic_weight = 2.5 if fasting_bs == 1 else 0.0
    age_weight = max(0.0, (age - 45.0) / 15.0)

    cardiometabolic_score = round(bp_excess * 1.4 + chol_excess * 1.3 + glycemic_weight + age_weight, 2)

    if risk_factors >= 3 or cardiometabolic_score >= 7.5:
        syndrome_tier = "HIGH_CARDIOMETABOLIC_RISK"
        guidance = "Initiate intensive lipid-lowering, antihypertensive, and glycemic management protocol."
    elif risk_factors == 2 or cardiometabolic_score >= 4.0:
        syndrome_tier = "MODERATE_METABOLIC_STRAIN"
        guidance = "Recommend structured metabolic lifestyle intervention and quarterly lipid/HbA1c monitoring."
    else:
        syndrome_tier = "OPTIMAL_METABOLIC_PROFILE"
        guidance = "Maintain current preventive nutrition and annual cardiovascular screening."

    return {
        "metabolic_risk_factors_count": risk_factors,
        "atherogenic_lipid_ratio_est": atherogenic_ratio_est,
        "cardiometabolic_index_score": cardiometabolic_score,
        "syndrome_tier": syndrome_tier,
        "clinical_guidance": guidance,
    }


def compute_chronotropic_reserve_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Quantifies autonomic chronotropic response during exercise stress testing:
    age-predicted peak HR (220 - age), achieved % of predicted peak HR,
    heart rate reserve utilization index, and chronotropic competence status.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    max_hr = float(patient.get("max_hr", 150) or 150)
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))

    predicted_peak_hr = round(max(100.0, 220.0 - age), 1)
    resting_hr_baseline = 72.0
    available_reserve = max(20.0, predicted_peak_hr - resting_hr_baseline)
    achieved_reserve = max(0.0, max_hr - resting_hr_baseline)

    peak_hr_pct = round((max_hr / predicted_peak_hr) * 100.0, 1)
    chronotropic_index = round(achieved_reserve / available_reserve, 3)

    if chronotropic_index < 0.62 or peak_hr_pct < 75.0:
        status = "SEVERE_CHRONOTROPIC_INCOMPETENCE"
        interpretation = "Markedly blunted heart rate response (<62% HR reserve); evaluate sinoatrial node dysfunction or ischemic limitation."
    elif chronotropic_index < 0.80 or peak_hr_pct < 85.0:
        status = "BORDERLINE_CHRONOTROPIC_RESERVE"
        interpretation = "Suboptimal chronotropic reserve (<80% HR reserve); correlate with beta-blocker therapy and stress perfusion."
    else:
        status = "NORMAL_CHRONOTROPIC_COMPETENCE"
        interpretation = "Adequate autonomic heart rate acceleration and chronotropic reserve."

    return {
        "age_predicted_max_hr_bpm": predicted_peak_hr,
        "achieved_max_hr_bpm": round(max_hr, 1),
        "pct_predicted_max_hr": peak_hr_pct,
        "chronotropic_reserve_index": chronotropic_index,
        "chronotropic_incompetence": bool(chronotropic_index < 0.80),
        "ischemic_co_limitation": bool(exercise_angina == 1 or oldpeak >= 1.5),
        "chronotropic_status": status,
        "clinical_interpretation": interpretation,
    }


def compute_pulse_pressure_stiffness_index(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates arterial pulse pressure, mean arterial pressure (MAP), and age-adjusted
    vascular stiffness risk from resting systolic blood pressure, age, and metabolic burden.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    systolic_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    cholesterol = float(patient.get("cholesterol", 190) or 190)
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)

    # Estimate diastolic BP using physiological pulse pressure widening with age and systolic load
    estimated_diastolic_bp = round(max(50.0, min(110.0, systolic_bp * 0.62 - (age - 45.0) * 0.15)), 1)
    pulse_pressure = round(max(20.0, systolic_bp - estimated_diastolic_bp), 1)
    mean_arterial_pressure = round(estimated_diastolic_bp + (pulse_pressure / 3.0), 1)
    stiffness_index = round(
        (pulse_pressure / 40.0) + max(0.0, (age - 45.0) / 30.0) + (0.25 if fasting_bs == 1 else 0.0) + (0.2 if cholesterol >= 240.0 else 0.0),
        3,
    )

    if pulse_pressure >= 60.0 or stiffness_index >= 2.0:
        compliance_tier = "HIGH_ARTERIAL_STIFFNESS"
        recommendation = "Evaluate isolated systolic hypertension, pulse wave velocity, and vascular compliance therapy."
    elif pulse_pressure >= 50.0 or stiffness_index >= 1.55:
        compliance_tier = "BORDERLINE_VASCULAR_COMPLIANCE"
        recommendation = "Monitor ambulatory pulse pressure and optimize sodium restriction and aerobic conditioning."
    else:
        compliance_tier = "NORMAL_ARTERIAL_COMPLIANCE"
        recommendation = "Arterial pulse pressure and estimated mean arterial perfusion within reference bounds."

    return {
        "resting_systolic_bp_mmhg": round(systolic_bp, 1),
        "estimated_diastolic_bp_mmhg": estimated_diastolic_bp,
        "estimated_pulse_pressure_mmhg": pulse_pressure,
        "mean_arterial_pressure_mmhg": mean_arterial_pressure,
        "vascular_stiffness_index": stiffness_index,
        "arterial_compliance_tier": compliance_tier,
        "clinical_recommendation": recommendation,
    }


def compute_myocardial_supply_demand_index(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates myocardial oxygen supply-demand balance (Subendocardial Viability Ratio /
    Buckberg index approximation) from exercise rate-pressure workload, diastolic perfusion
    window at peak heart rate, ST depression (oldpeak), and angina status.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    systolic_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)

    estimated_diastolic_bp = round(max(50.0, min(110.0, systolic_bp * 0.62 - (age - 45.0) * 0.15)), 1)
    cycle_ms = 60000.0 / max_hr
    systolic_duration_ms = min(cycle_ms * 0.72, 210.0 + 0.55 * max_hr)
    diastolic_perfusion_ms = max(80.0, cycle_ms - systolic_duration_ms)

    # Supply proxy (DPTI) vs Demand proxy (SPTI) penalized by ischemic ST depression
    ischemic_drag = 1.0 + 0.15 * oldpeak + (0.12 if exercise_angina == 1 else 0.0)
    supply_index = estimated_diastolic_bp * diastolic_perfusion_ms
    demand_index = systolic_bp * systolic_duration_ms * ischemic_drag
    sevr_ratio = round(supply_index / max(1.0, demand_index), 3)
    rate_pressure_product_k = round((systolic_bp * max_hr) / 1000.0, 2)

    if sevr_ratio < 0.75 or (oldpeak >= 2.0 and exercise_angina == 1):
        balance_tier = "CRITICAL_SUBENDOCARDIAL_ISCHEMIA"
        guidance = "Markedly reduced subendocardial oxygen supply-demand ratio; prioritize anti-ischemic therapy and coronary perfusion workup."
    elif sevr_ratio < 1.05 or rate_pressure_product_k >= 20.0:
        balance_tier = "BORDERLINE_PERFUSION_RESERVE"
        guidance = "Suboptimal diastolic perfusion reserve under peak cardiac workload; evaluate heart-rate control and afterload reduction."
    else:
        balance_tier = "ADEQUATE_MYOCARDIAL_SUPPLY_DEMAND"
        guidance = "Myocardial oxygen supply-demand ratio and diastolic coronary perfusion window within physiological bounds."

    return {
        "subendocardial_viability_ratio": sevr_ratio,
        "diastolic_perfusion_time_ms": round(diastolic_perfusion_ms, 1),
        "systolic_ejection_time_ms": round(systolic_duration_ms, 1),
        "rate_pressure_product_k": rate_pressure_product_k,
        "supply_demand_tier": balance_tier,
        "clinical_guidance": guidance,
    }


def compute_coronary_perfusion_pressure_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates coronary perfusion pressure (CPP = estimated DBP - estimated LVEDP)
    and myocardial perfusion reserve index from resting hemodynamics, ST depression
    (oldpeak), fluoroscopic vessel involvement (ca), and exercise-induced angina.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    systolic_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    ca = max(0, int(patient.get("ca", 0) or 0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)

    estimated_diastolic_bp = round(max(50.0, min(110.0, systolic_bp * 0.62 - (age - 45.0) * 0.15)), 1)
    # Estimated LVEDP rises with ischemic stiffness (oldpeak, vessel burden, angina)
    estimated_lvedp = round(
        min(36.0, 10.0 + oldpeak * 4.5 + ca * 3.0 + (3.5 if exercise_angina == 1 else 0.0)),
        1,
    )
    coronary_perfusion_pressure = round(max(15.0, estimated_diastolic_bp - estimated_lvedp), 1)
    perfusion_reserve_index = round(
        coronary_perfusion_pressure / max(1.0, (max_hr / 100.0) * 45.0),
        3,
    )

    if coronary_perfusion_pressure < 50.0 or (ca >= 2 and oldpeak >= 2.0):
        perfusion_tier = "CRITICAL_CORONARY_HYPOPERFUSION"
        guidance = "Critically narrowed diastolic coronary driving pressure; expedite coronary angiography and anti-ischemic unloading."
    elif coronary_perfusion_pressure < 62.0 or perfusion_reserve_index < 0.9:
        perfusion_tier = "REDUCED_PERFUSION_RESERVE"
        guidance = "Moderately reduced coronary perfusion gradient under peak workload; optimize preload/afterload and schedule stress imaging."
    else:
        perfusion_tier = "ADEQUATE_CORONARY_PERFUSION"
        guidance = "Estimated diastolic coronary perfusion pressure and reserve remain within physiological range."

    return {
        "estimated_diastolic_bp_mmhg": estimated_diastolic_bp,
        "estimated_lvedp_mmhg": estimated_lvedp,
        "coronary_perfusion_pressure_mmhg": coronary_perfusion_pressure,
        "myocardial_perfusion_reserve_index": perfusion_reserve_index,
        "perfusion_tier": perfusion_tier,
        "clinical_guidance": guidance,
    }


def compute_autonomic_tone_recovery_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates post-exercise 1-minute heart rate recovery (HRR) proxy, chronotropic
    reserve utilization, and vagal reactivation balance from resting hemodynamics,
    peak heart rate, ST-segment morphology, and ischemic triggers.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    st_slope = int(patient.get("st_slope", 2) or 2)
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)

    age_predicted_max_hr = round(max(60.0, 220.0 - age), 1)
    hr_reserve_ratio = round(min(1.2, max_hr / age_predicted_max_hr), 3)

    base_hrr = max_hr * 0.22 * hr_reserve_ratio
    slope_penalty = 5.5 if st_slope >= 3 else (3.0 if st_slope == 2 else 0.0)
    ischemic_penalty = (
        oldpeak * 3.8
        + slope_penalty
        + (4.5 if exercise_angina == 1 else 0.0)
        + (2.0 if fasting_bs == 1 else 0.0)
        + max(0.0, (resting_bp - 130.0) * 0.08)
    )
    estimated_hrr_1min = round(max(4.0, base_hrr - ischemic_penalty), 1)
    autonomic_balance_index = round(
        max(0.0, min(100.0, (estimated_hrr_1min / 30.0) * 70.0 + hr_reserve_ratio * 30.0 - oldpeak * 5.0)),
        1,
    )

    if estimated_hrr_1min < 12.0 or (autonomic_balance_index < 45.0 and exercise_angina == 1):
        recovery_tier = "SEVERELY_BLUNTED_HR_RECOVERY"
        guidance = "Markedly blunted post-exercise vagal reactivation; high autonomic cardiovascular risk—prioritize ischemia and arrhythmia evaluation."
    elif estimated_hrr_1min < 18.0 or autonomic_balance_index < 65.0:
        recovery_tier = "IMPAIRED_VAGAL_REACTIVATION"
        guidance = "Suboptimal parasympathetic heart rate recovery reserve; evaluate autonomic conditioning, glycemic control, and beta-adrenergic tone."
    else:
        recovery_tier = "PRESERVED_AUTONOMIC_RECOVERY"
        guidance = "Estimated 1-minute heart rate recovery and autonomic vagal balance remain within physiological reference bounds."

    return {
        "age_predicted_max_hr_bpm": age_predicted_max_hr,
        "hr_reserve_utilization_ratio": hr_reserve_ratio,
        "estimated_hrr_1min_bpm": estimated_hrr_1min,
        "autonomic_balance_index": autonomic_balance_index,
        "autonomic_recovery_tier": recovery_tier,
        "clinical_guidance": guidance,
    }


def compute_ventricular_workload_reserve_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates myocardial oxygen consumption (MVO2 proxy), left ventricular workload
    strain index, and cardiovascular reserve headroom from resting BP, peak HR,
    age, ischemic ST depression (oldpeak), exercise angina, and fluoroscopic vessels.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    ca = max(0, int(patient.get("ca", 0) or 0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)

    rpp = resting_bp * max_hr
    # Gobel linear calibration approximation: MVO2 (mL/100g/min) ≈ 0.0014 * RPP - 6.3
    mvo2_proxy = round(max(4.0, 0.0014 * rpp - 6.3), 2)

    age_predicted_max = max(60.0, 220.0 - age)
    hr_utilization_pct = round(min(115.0, (max_hr / age_predicted_max) * 100.0), 1)

    strain_index = round(
        max(
            0.0,
            min(
                100.0,
                (max(0.0, resting_bp - 115.0) * 0.45)
                + (oldpeak * 11.5)
                + (ca * 9.0)
                + (12.0 if exercise_angina == 1 else 0.0)
                + max(0.0, (140.0 - max_hr) * 0.25),
            ),
        ),
        1,
    )
    reserve_headroom_pct = round(max(0.0, min(100.0, 100.0 - strain_index)), 1)

    if strain_index >= 55.0 or (ca >= 2 and oldpeak >= 2.0):
        workload_tier = "CRITICAL_VENTRICULAR_STRAIN"
        guidance = "Elevated myocardial oxygen demand with marked left ventricular strain; prioritize unloading therapy and ischemic workup."
    elif strain_index >= 30.0 or mvo2_proxy >= 24.0:
        workload_tier = "MODERATE_WORKLOAD_LIMITATION"
        guidance = "Moderate ventricular workload strain and narrowed reserve headroom; optimize afterload and heart-rate control."
    else:
        workload_tier = "PRESERVED_VENTRICULAR_RESERVE"
        guidance = "Myocardial workload and ventricular reserve headroom remain within physiological tolerance."

    return {
        "mvo2_proxy_ml_per_100g_min": mvo2_proxy,
        "hr_utilization_pct": hr_utilization_pct,
        "lv_workload_strain_index": strain_index,
        "cardiac_reserve_headroom_pct": reserve_headroom_pct,
        "ventricular_workload_tier": workload_tier,
        "clinical_guidance": guidance,
    }


def compute_coronary_calcium_plaque_risk(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates coronary atherosclerotic plaque burden (Agatston CAC score proxy),
    age-adjusted plaque percentile, and multi-vessel involvement risk from fluoroscopic
    vessel count (ca), thallium perfusion defect, lipids, glycemic state, BP, and age.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    sex = int(patient.get("sex", 1) or 0)
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    cholesterol = float(patient.get("cholesterol", 190) or 190)
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    ca = max(0, int(patient.get("ca", 0) or 0))
    thal = int(patient.get("thal", 2) or 2)

    vessel_base = ca * 145.0
    age_accel = max(0.0, age - 45.0) * (3.2 if sex == 1 else 2.2)
    lipid_burden = max(0.0, cholesterol - 190.0) * 0.65
    metabolic_burden = 45.0 if fasting_bs == 1 else 0.0
    bp_burden = max(0.0, resting_bp - 125.0) * 0.9
    perfusion_burden = 75.0 if thal == 3 else (40.0 if thal == 1 else 0.0)
    ischemic_burden = oldpeak * 22.0

    estimated_cac = round(
        max(0.0, vessel_base + age_accel + lipid_burden + metabolic_burden + bp_burden + perfusion_burden + ischemic_burden),
        1,
    )
    plaque_percentile = round(min(99.0, max(1.0, (estimated_cac / 520.0) * 90.0 + (ca * 4.0))), 1)
    multi_vessel = ca >= 2

    if estimated_cac >= 400.0 or multi_vessel:
        plaque_tier = "EXTENSIVE_CORONARY_PLAQUE"
        guidance = "High estimated calcified coronary plaque burden; prioritize aggressive statin/antiplatelet therapy and coronary CT/angiography review."
    elif estimated_cac >= 100.0 or ca == 1:
        plaque_tier = "MODERATE_ATHEROSCLEROTIC_PLAQUE"
        guidance = "Moderate atherosclerotic plaque risk; initiate structured lipid lowering, BP control, and preventive cardiology follow-up."
    else:
        plaque_tier = "MINIMAL_PLAQUE_BURDEN"
        guidance = "Low estimated coronary calcium plaque burden; maintain guideline-directed lifestyle and routine risk-factor surveillance."

    return {
        "estimated_cac_score_agatston": estimated_cac,
        "plaque_burden_percentile": plaque_percentile,
        "fluoroscopic_vessels_involved": ca,
        "multi_vessel_involvement": multi_vessel,
        "plaque_risk_tier": plaque_tier,
        "clinical_guidance": guidance,
    }


def compute_diastolic_filling_stiffness_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates left ventricular diastolic filling pressure proxy (E/e' surrogate),
    myocardial relaxation impairment index, and HFpEF risk tier from age, resting BP,
    fasting glycemic status, resting ECG hypertrophy/ST findings, oldpeak, and peak HR.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    resting_ecg = int(patient.get("resting_ecg", 0) or 0)
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))

    # Non-invasive E/e' surrogate rising with age, afterload, LVH/ECG abnormalities, and ischemia
    estimated_e_eprime = round(
        max(
            5.5,
            6.0
            + max(0.0, age - 40.0) * 0.12
            + max(0.0, resting_bp - 120.0) * 0.06
            + (1.8 if resting_ecg >= 1 else 0.0)
            + (1.2 if fasting_bs == 1 else 0.0)
            + oldpeak * 1.1,
        ),
        2,
    )
    relaxation_impairment_index = round(
        max(
            0.0,
            min(
                100.0,
                (estimated_e_eprime - 6.0) * 7.5 + max(0.0, (145.0 - max_hr) * 0.35),
            ),
        ),
        1,
    )

    if estimated_e_eprime >= 14.0 or relaxation_impairment_index >= 65.0:
        diastolic_tier = "ELEVATED_FILLING_PRESSURE_HFPEF_RISK"
        guidance = "Elevated estimated LV filling pressure (E/e' surrogate >= 14); evaluate with Doppler echocardiography and aggressive BP/volume control."
    elif estimated_e_eprime >= 10.0 or relaxation_impairment_index >= 35.0:
        diastolic_tier = "IMPAIRED_RELAXATION_GRADE_I"
        guidance = "Mild-to-moderate diastolic relaxation impairment; optimize antihypertensive therapy, glycemic balance, and aerobic conditioning."
    else:
        diastolic_tier = "NORMAL_DIASTOLIC_COMPLIANCE"
        guidance = "Estimated LV diastolic filling pressure and ventricular relaxation remain within physiological bounds."

    return {
        "estimated_e_eprime_ratio": estimated_e_eprime,
        "relaxation_impairment_index": relaxation_impairment_index,
        "diastolic_compliance_tier": diastolic_tier,
        "clinical_guidance": guidance,
    }


def compute_ventricular_arterial_coupling_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates Effective Arterial Elastance (Ea proxy), End-Systolic LV Elastance (Ees proxy),
    Ventricular-Arterial Coupling Ratio (Ea/Ees), and mechanical efficiency from resting BP,
    peak heart rate, age, ST depression (oldpeak), exercise angina, and fluoroscopic vessels.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    ca = max(0, int(patient.get("ca", 0) or 0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)

    # End-systolic pressure ≈ 0.9 * SBP; stroke volume proxy decreases with age/ischemia
    end_systolic_bp = 0.9 * resting_bp
    sv_proxy_ml = max(35.0, 78.0 - max(0.0, age - 40.0) * 0.35 - oldpeak * 4.5 - ca * 4.0)
    ea_proxy = round(end_systolic_bp / sv_proxy_ml, 3)

    # End-systolic elastance proxy reflects contractile reserve adjusted for ischemia/angina
    hr_factor = min(1.15, max(0.65, max_hr / 155.0))
    ischemic_attenuation = max(0.45, 1.0 - oldpeak * 0.09 - ca * 0.08 - (0.1 if exercise_angina == 1 else 0.0))
    ees_proxy = round(max(0.8, 2.35 * hr_factor * ischemic_attenuation), 3)

    va_ratio = round(ea_proxy / max(0.1, ees_proxy), 3)
    # Mechanical efficiency peaks near Ea/Ees ≈ 0.5-1.0 and falls as Ea/Ees > 1.2
    efficiency_pct = round(max(15.0, min(95.0, 100.0 / (1.0 + 0.5 * va_ratio))), 1)

    if va_ratio >= 1.45 or (ca >= 2 and oldpeak >= 2.0):
        coupling_tier = "SEVERE_VA_UNCOUPLING"
        guidance = "Marked ventricular-arterial afterload mismatch (Ea/Ees >= 1.45); prioritize arterial vasodilation, afterload unloading, and ischemia evaluation."
    elif va_ratio >= 1.1 or efficiency_pct < 62.0:
        coupling_tier = "BORDERLINE_AFTERLOAD_MISMATCH"
        guidance = "Suboptimal ventricular-arterial mechanical efficiency; optimize blood pressure targets and myocardial contractile reserve."
    else:
        coupling_tier = "OPTIMAL_VA_COUPLING"
        guidance = "Ventricular-arterial elastance coupling ratio and mechanical efficiency remain within physiological bounds."

    return {
        "ea_proxy_mmhg_per_ml": ea_proxy,
        "ees_proxy_mmhg_per_ml": ees_proxy,
        "va_coupling_ratio": va_ratio,
        "mechanical_efficiency_pct": efficiency_pct,
        "va_coupling_tier": coupling_tier,
        "clinical_guidance": guidance,
    }


def compute_aortic_wave_reflection_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates Central Augmentation Index (AIx proxy), Aortic Pulse Wave Velocity (PWV proxy),
    and Central-to-Peripheral Pulse Pressure Amplification from age, resting BP, peak HR,
    cholesterol, fasting glycemic state, and ST depression (oldpeak).
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    cholesterol = max(100.0, float(patient.get("cholesterol", 200) or 200))
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))

    # Aortic PWV proxy (m/s): baseline ~5.8 rising with age, SBP, glycemic & lipid stiffening
    aortic_pwv = round(
        max(
            4.8,
            5.8
            + max(0.0, age - 30.0) * 0.095
            + max(0.0, resting_bp - 115.0) * 0.045
            + (0.9 if fasting_bs == 1 else 0.0)
            + max(0.0, cholesterol - 200.0) * 0.008,
        ),
        2,
    )
    # Central Augmentation Index proxy (%)
    augmentation_index = round(
        max(
            -5.0,
            min(
                55.0,
                8.0
                + (age - 35.0) * 0.55
                + max(0.0, resting_bp - 120.0) * 0.22
                + oldpeak * 2.5
                - max(0.0, max_hr - 150.0) * 0.12,
            ),
        ),
        1,
    )
    # Pulse pressure amplification falls toward 1.0 as central aorta stiffens
    pp_amplification = round(max(1.0, min(1.65, 1.55 - (aortic_pwv - 5.5) * 0.075)), 3)

    if aortic_pwv >= 10.5 or augmentation_index >= 35.0:
        reflection_tier = "MARKED_AORTIC_STIFFENING"
        guidance = "Elevated aortic pulse wave velocity (>= 10.5 m/s proxy) and premature wave reflection; prioritize vasodilatory antihypertensives and vascular risk reduction."
    elif aortic_pwv >= 8.2 or augmentation_index >= 22.0:
        reflection_tier = "ELEVATED_WAVE_REFLECTION"
        guidance = "Moderately increased central arterial wave reflection; monitor systolic blood pressure, lipid targets, and aerobic vascular conditioning."
    else:
        reflection_tier = "PRESERVED_AORTIC_ELASTICITY"
        guidance = "Estimated aortic pulse wave velocity and central wave reflection remain within physiological elastic bounds."

    return {
        "aortic_pwv_m_per_s": aortic_pwv,
        "augmentation_index_pct": augmentation_index,
        "pp_amplification_ratio": pp_amplification,
        "wave_reflection_tier": reflection_tier,
        "clinical_guidance": guidance,
    }


def compute_microvascular_resistance_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates Index of Microcirculatory Resistance (IMR proxy), Coronary Flow Reserve
    (CFR proxy), and endothelial microvascular dysfunction burden from age, resting BP,
    lipids, fasting glycemic status, peak heart rate, ST depression, and angiographic burden.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    cholesterol = max(100.0, float(patient.get("cholesterol", 200) or 200))
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    st_slope = int(patient.get("st_slope", 2) or 2)
    ca = max(0, int(patient.get("ca", 0) or 0))

    imr_proxy = round(
        max(
            12.0,
            14.5
            + max(0.0, age - 40.0) * 0.22
            + max(0.0, resting_bp - 120.0) * 0.14
            + (4.5 if fasting_bs == 1 else 0.0)
            + max(0.0, cholesterol - 200.0) * 0.03
            + oldpeak * 3.8
            + (4.0 if exercise_angina == 1 else 0.0)
            + (3.2 if st_slope == 3 else 0.0)
            + ca * 2.5,
        ),
        1,
    )

    hr_reserve_boost = max(-0.25, min(0.45, (max_hr - 140.0) * 0.008))
    cfr_proxy = round(
        max(1.05, min(4.2, 3.25 - (imr_proxy - 15.0) * 0.042 + hr_reserve_boost)),
        2,
    )
    dysfunction_index = round(
        max(0.0, min(100.0, (imr_proxy - 12.0) * 1.65 + max(0.0, 2.5 - cfr_proxy) * 22.0)),
        1,
    )

    if imr_proxy >= 35.0 or cfr_proxy < 2.0:
        tier = "SEVERE_MICROVASCULAR_DYSFUNCTION"
        guidance = "Elevated estimated microcirculatory resistance (IMR proxy >= 35) with reduced coronary flow reserve (< 2.0); evaluate for coronary microvascular dysfunction and optimize anti-ischemic therapy."
    elif imr_proxy >= 25.0 or cfr_proxy < 2.4:
        tier = "BORDERLINE_ENDOTHELIAL_IMPAIRMENT"
        guidance = "Mild-to-moderate coronary endothelial resistance elevation; reinforce BP/glycemic control, statin optimization, and graded aerobic conditioning."
    else:
        tier = "PRESERVED_MICROVASCULAR_FLOW"
        guidance = "Estimated coronary microcirculatory resistance and vasodilatory flow reserve remain within physiological bounds."

    return {
        "imr_proxy_units": imr_proxy,
        "cfr_proxy_ratio": cfr_proxy,
        "microvascular_dysfunction_index": dysfunction_index,
        "microvascular_tier": tier,
        "clinical_guidance": guidance,
    }


def compute_myocardial_oxygen_efficiency_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates Myocardial Mechanical Efficiency (MME proxy, %), Subendocardial Viability
    Ratio (Buckberg SEVR proxy), and rate-pressure oxygen cost efficiency from age,
    resting BP, lipids, peak heart rate, ST depression, angina, and angiographic burden.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    cholesterol = max(100.0, float(patient.get("cholesterol", 200) or 200))
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    st_slope = int(patient.get("st_slope", 2) or 2)
    ca = max(0, int(patient.get("ca", 0) or 0))

    rpp = round(resting_bp * max_hr, 1)
    hr_component = max(-0.15, min(0.20, (max_hr - 140.0) * 0.003))
    sevr_proxy = round(
        max(
            0.65,
            min(
                2.20,
                1.85
                - max(0.0, resting_bp - 115.0) * 0.006
                - max(0.0, age - 35.0) * 0.005
                - oldpeak * 0.14
                - (0.18 if exercise_angina == 1 else 0.0)
                - (0.12 if st_slope == 3 else 0.0)
                - ca * 0.08
                + hr_component,
            ),
        ),
        2,
    )

    mme_proxy_pct = round(
        max(
            10.0,
            min(
                36.0,
                29.5
                - max(0.0, resting_bp - 118.0) * 0.10
                - max(0.0, age - 40.0) * 0.08
                - max(0.0, cholesterol - 200.0) * 0.015
                - oldpeak * 2.1
                - (2.8 if exercise_angina == 1 else 0.0)
                - (1.8 if st_slope == 3 else 0.0)
                - ca * 1.4,
            ),
        ),
        1,
    )

    efficiency_score = round(
        max(0.0, min(100.0, (mme_proxy_pct - 10.0) * 2.6 + max(0.0, sevr_proxy - 0.65) * 32.0)),
        1,
    )

    if sevr_proxy < 1.10 or mme_proxy_pct < 18.0:
        tier = "IMPAIRED_OXYGEN_EFFICIENCY"
        guidance = "Reduced estimated myocardial mechanical efficiency (< 18%) or subendocardial viability ratio (< 1.10); prioritize afterload reduction, heart-rate modulation, and anti-ischemic workup."
    elif sevr_proxy < 1.35 or mme_proxy_pct < 24.0:
        tier = "BORDERLINE_METABOLIC_RESERVE"
        guidance = "Mild-to-moderate myocardial oxygen efficiency attenuation; optimize blood pressure, lipid profile, and structured aerobic conditioning."
    else:
        tier = "OPTIMAL_MYOCARDIAL_EFFICIENCY"
        guidance = "Estimated myocardial mechanical efficiency and subendocardial oxygen supply-to-demand ratio remain within optimal physiological bounds."

    return {
        "rate_pressure_product": rpp,
        "sevr_proxy_ratio": sevr_proxy,
        "mme_proxy_pct": mme_proxy_pct,
        "oxygen_efficiency_score": efficiency_score,
        "efficiency_tier": tier,
        "clinical_guidance": guidance,
    }


def compute_coronary_collateral_reserve_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates Coronary Collateral Flow Index (CFI proxy), collateral recruitment potential,
    and ischemic tolerance margin from age, resting BP, lipids, glycemic status, peak heart
    rate, ST depression, angina, and angiographic vessel burden.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    cholesterol = max(100.0, float(patient.get("cholesterol", 200) or 200))
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    st_slope = int(patient.get("st_slope", 2) or 2)
    ca = max(0, int(patient.get("ca", 0) or 0))

    cfi_proxy = round(
        max(
            0.05,
            min(
                0.45,
                0.38
                - max(0.0, age - 40.0) * 0.0022
                - max(0.0, resting_bp - 120.0) * 0.0014
                - max(0.0, cholesterol - 200.0) * 0.0003
                - (0.045 if fasting_bs == 1 else 0.0)
                - oldpeak * 0.032
                - (0.045 if exercise_angina == 1 else 0.0)
                - (0.025 if st_slope == 3 else 0.0)
                - ca * 0.028
                + max(-0.03, min(0.04, (max_hr - 145.0) * 0.0008)),
            ),
        ),
        3,
    )

    ischemic_tolerance_margin = round(
        max(
            0.0,
            min(
                100.0,
                (cfi_proxy - 0.05) / 0.40 * 75.0
                + max(0.0, min(25.0, (max_hr - 100.0) * 0.25))
                - oldpeak * 5.0
                - (8.0 if exercise_angina == 1 else 0.0),
            ),
        ),
        1,
    )

    recruitment_score = round(
        max(0.0, min(100.0, (cfi_proxy / 0.45) * 65.0 + ischemic_tolerance_margin * 0.35)),
        1,
    )

    if cfi_proxy < 0.18 or recruitment_score < 40.0:
        tier = "POOR_COLLATERAL_RESERVE"
        guidance = "Low estimated coronary collateral flow index (< 0.18) and limited ischemic tolerance; evaluate for high-grade obstructive disease and aggressive endothelial protection."
    elif cfi_proxy < 0.27 or recruitment_score < 68.0:
        tier = "MODERATE_COLLATERAL_ADAPTATION"
        guidance = "Intermediate collateral recruitment potential; prioritize glycemic/lipid control, supervised aerobic conditioning, and serial ischemic monitoring."
    else:
        tier = "ROBUST_COLLATERAL_RESERVE"
        guidance = "Estimated coronary collateral flow index and ischemic tolerance margin indicate favorable microvascular recruitment capacity."

    return {
        "cfi_proxy": cfi_proxy,
        "ischemic_tolerance_margin": ischemic_tolerance_margin,
        "collateral_recruitment_score": recruitment_score,
        "collateral_reserve_tier": tier,
        "clinical_guidance": guidance,
    }


def compute_baroreflex_sensitivity_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates arterial Baroreflex Sensitivity (BRS proxy, ms/mmHg), vagal tone index,
    and blood pressure variability risk from age, resting BP, lipids, fasting glycemia,
    peak heart rate, exercise angina, ST depression, and ST slope.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    cholesterol = max(100.0, float(patient.get("cholesterol", 200) or 200))
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    st_slope = int(patient.get("st_slope", 2) or 2)

    brs_ms_per_mmhg = round(
        max(
            2.0,
            min(
                25.0,
                21.0
                - max(0.0, age - 25.0) * 0.22
                - max(0.0, resting_bp - 115.0) * 0.11
                - max(0.0, cholesterol - 190.0) * 0.012
                - (2.8 if fasting_bs == 1 else 0.0)
                - oldpeak * 1.4
                - (2.2 if exercise_angina == 1 else 0.0)
                - (1.4 if st_slope == 3 else 0.0)
                + max(-2.0, min(3.0, (max_hr - 145.0) * 0.05)),
            ),
        ),
        2,
    )

    vagal_tone_index = round(
        max(
            0.0,
            min(
                100.0,
                ((brs_ms_per_mmhg - 2.0) / 23.0) * 80.0
                + max(0.0, min(20.0, (max_hr - 100.0) * 0.22))
                - (6.0 if exercise_angina == 1 else 0.0),
            ),
        ),
        1,
    )

    bp_variability_risk = round(
        max(0.0, min(100.0, 100.0 - vagal_tone_index + max(0.0, resting_bp - 130.0) * 0.35)),
        1,
    )

    if brs_ms_per_mmhg < 6.5 or vagal_tone_index < 38.0:
        tier = "IMPAIRED_BAROREFLEX_SENSITIVITY"
        guidance = "Markedly reduced estimated baroreflex sensitivity (< 6.5 ms/mmHg) and elevated BP lability risk; prioritize sympathetic modulation, tight BP control, and autonomic arrhythmia surveillance."
    elif brs_ms_per_mmhg < 12.0 or vagal_tone_index < 65.0:
        tier = "BORDERLINE_BAROREFLEX_TONE"
        guidance = "Moderately attenuated vagal baroreflex buffering; recommend structured aerobic conditioning, home BP variability tracking, and cardiometabolic risk optimization."
    else:
        tier = "PRESERVED_BAROREFLEX_SENSITIVITY"
        guidance = "Preserved estimated baroreflex sensitivity and vagal tone indicate resilient autonomic blood pressure buffering."

    return {
        "brs_ms_per_mmhg": brs_ms_per_mmhg,
        "vagal_tone_index": vagal_tone_index,
        "bp_variability_risk": bp_variability_risk,
        "baroreflex_tier": tier,
        "clinical_guidance": guidance,
    }


def compute_endothelial_shear_stress_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates arterial wall shear stress (WSS proxy, dyn/cm^2), flow-mediated dilation
    (FMD proxy, %), and nitric oxide (NO) bioavailability index from age, resting BP,
    lipids, fasting glycemia, peak heart rate, exercise angina, ST depression, vessels, and thallium score.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    cholesterol = max(100.0, float(patient.get("cholesterol", 200) or 200))
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    ca = max(0, int(patient.get("ca", 0) or 0))
    thal = int(patient.get("thal", 2) or 2)

    wall_shear_stress = round(
        max(
            4.0,
            min(
                28.0,
                22.0
                - max(0.0, age - 30.0) * 0.16
                - max(0.0, resting_bp - 115.0) * 0.10
                - max(0.0, cholesterol - 185.0) * 0.015
                - (2.4 if fasting_bs == 1 else 0.0)
                - oldpeak * 1.1
                - (1.8 if exercise_angina == 1 else 0.0)
                - ca * 1.2
                + max(-1.5, min(2.5, (max_hr - 145.0) * 0.04)),
            ),
        ),
        2,
    )

    flow_mediated_dilation = round(
        max(
            1.5,
            min(
                14.0,
                ((wall_shear_stress - 4.0) / 24.0) * 10.5
                + 2.5
                - (1.2 if fasting_bs == 1 else 0.0)
                - (0.8 if thal == 3 else 0.0),
            ),
        ),
        2,
    )

    no_bioavailability = round(
        max(
            0.0,
            min(
                100.0,
                ((wall_shear_stress - 4.0) / 24.0) * 55.0
                + ((flow_mediated_dilation - 1.5) / 12.5) * 45.0,
            ),
        ),
        1,
    )

    if wall_shear_stress < 11.0 or no_bioavailability < 38.0:
        tier = "PROATHEROGENIC_LOW_SHEAR"
        guidance = "Low estimated endothelial wall shear stress (< 11 dyn/cm^2) and blunted NO bioavailability; prioritize intensive lipid/BP lowering, glycemic control, and endothelial protection."
    elif wall_shear_stress < 16.0 or no_bioavailability < 65.0:
        tier = "BORDERLINE_SHEAR_DYSFUNCTION"
        guidance = "Intermediate shear-mediated vasoreactivity; encourage regular aerobic shear-conditioning exercise and cardiometabolic risk factor optimization."
    else:
        tier = "PROTECTIVE_LAMINAR_SHEAR"
        guidance = "Preserved laminar wall shear stress and flow-mediated dilation indicate healthy nitric oxide endothelial signaling."

    return {
        "wall_shear_stress_dyne_cm2": wall_shear_stress,
        "flow_mediated_dilation_pct": flow_mediated_dilation,
        "no_bioavailability_index": no_bioavailability,
        "endothelial_shear_tier": tier,
        "clinical_guidance": guidance,
    }


def compute_left_ventricular_strain_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates Left Ventricular Global Longitudinal Strain (GLS proxy, negative %),
    myocardial work efficiency index, and mechanical dyssynchrony risk from age,
    resting BP, peak heart rate, ST depression, angina, ST slope, ECG, and vessel burden.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    resting_ecg = int(patient.get("resting_ecg", 0) or 0)
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    st_slope = int(patient.get("st_slope", 2) or 2)
    ca = max(0, int(patient.get("ca", 0) or 0))

    gls_magnitude = round(
        max(
            7.0,
            min(
                23.5,
                21.8
                - max(0.0, age - 35.0) * 0.09
                - max(0.0, resting_bp - 120.0) * 0.065
                - (1.4 if fasting_bs == 1 else 0.0)
                - (1.2 if resting_ecg >= 1 else 0.0)
                - oldpeak * 1.15
                - (1.5 if exercise_angina == 1 else 0.0)
                - (1.0 if st_slope == 3 else 0.0)
                - ca * 1.05
                + max(-1.5, min(1.8, (max_hr - 145.0) * 0.03)),
            ),
        ),
        2,
    )
    gls_pct = round(-gls_magnitude, 2)

    work_efficiency_pct = round(
        max(
            55.0,
            min(
                98.0,
                72.0
                + (gls_magnitude - 10.0) * 1.75
                - max(0.0, resting_bp - 130.0) * 0.14
                - oldpeak * 2.1
                - (2.5 if resting_ecg >= 1 else 0.0),
            ),
        ),
        1,
    )

    dyssynchrony_risk = round(
        max(
            0.0,
            min(
                100.0,
                100.0 - ((gls_magnitude - 7.0) / 16.5) * 65.0 - ((work_efficiency_pct - 55.0) / 43.0) * 35.0,
            ),
        ),
        1,
    )

    if gls_magnitude < 14.0 or dyssynchrony_risk >= 62.0:
        tier = "IMPAIRED_LONGITUDINAL_STRAIN"
        guidance = "Markedly attenuated estimated global longitudinal strain (|GLS| < 14%) and elevated mechanical dyssynchrony risk; prioritize echocardiographic strain quantification and guideline-directed afterload unloading."
    elif gls_magnitude < 18.0 or dyssynchrony_risk >= 35.0:
        tier = "BORDERLINE_STRAIN_ATTENUATION"
        guidance = "Mildly reduced subendocardial longitudinal deformation reserve; optimize systolic blood pressure, glycemic control, and serial ventricular function surveillance."
    else:
        tier = "PRESERVED_LONGITUDINAL_STRAIN"
        guidance = "Preserved estimated global longitudinal strain and myocardial work efficiency within normal contractile bounds."

    return {
        "gls_proxy_pct": gls_pct,
        "myocardial_work_efficiency_pct": work_efficiency_pct,
        "mechanical_dyssynchrony_risk": dyssynchrony_risk,
        "lv_strain_tier": tier,
        "clinical_guidance": guidance,
    }


def compute_diastolic_torsion_recoil_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates left ventricular early diastolic untwisting/torsion recoil velocity proxy (deg/s),
    isovolumic relaxation time proxy (IVRT, ms), and diastolic recoil reserve score from age,
    resting BP, glycemic state, ECG findings, peak HR, ST depression, angina, and vessel burden.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    resting_ecg = int(patient.get("resting_ecg", 0) or 0)
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    ca = max(0, int(patient.get("ca", 0) or 0))

    untwisting_rate = round(
        max(
            28.0,
            min(
                130.0,
                115.0
                - max(0.0, age - 30.0) * 0.75
                - max(0.0, resting_bp - 118.0) * 0.45
                - (6.0 if fasting_bs == 1 else 0.0)
                - (5.0 if resting_ecg >= 1 else 0.0)
                - oldpeak * 7.5
                - (6.5 if exercise_angina == 1 else 0.0)
                - ca * 5.5
                + max(-6.0, min(8.0, (max_hr - 145.0) * 0.15)),
            ),
        ),
        1,
    )

    ivrt_proxy_ms = round(
        max(
            58.0,
            min(
                145.0,
                66.0
                + (120.0 - untwisting_rate) * 0.65
                + (6.0 if resting_ecg >= 1 else 0.0),
            ),
        ),
        1,
    )

    recoil_reserve_score = round(
        max(
            0.0,
            min(
                100.0,
                ((untwisting_rate - 28.0) / 102.0) * 65.0
                + ((145.0 - ivrt_proxy_ms) / 87.0) * 35.0,
            ),
        ),
        1,
    )

    if untwisting_rate < 65.0 or recoil_reserve_score < 42.0:
        tier = "IMPAIRED_DIASTOLIC_RECOIL"
        guidance = "Markedly blunted estimated early diastolic untwisting velocity (< 65 deg/s) and prolonged IVRT; prioritize echocardiographic diastolic evaluation and aggressive afterload/ischemia control."
    elif untwisting_rate < 88.0 or recoil_reserve_score < 70.0:
        tier = "BORDERLINE_RELAXATION_DELAY"
        guidance = "Mild-to-moderate attenuation in diastolic torsion recoil; optimize systolic blood pressure, glycemic control, and structured aerobic conditioning."
    else:
        tier = "PRESERVED_DIASTOLIC_RECOIL"
        guidance = "Preserved estimated early diastolic untwisting velocity and relaxation timing within physiological bounds."

    return {
        "untwisting_rate_deg_per_s": untwisting_rate,
        "ivrt_proxy_ms": ivrt_proxy_ms,
        "recoil_reserve_score": recoil_reserve_score,
        "diastolic_recoil_tier": tier,
        "clinical_guidance": guidance,
    }


def compute_pulmonary_arterial_stiffness_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates pulmonary arterial capacitance proxy (PAC, mL/mmHg), pulmonary vascular
    resistance proxy (PVR, Wood units), and right-ventricular-to-pulmonary-arterial (RV-PA)
    coupling index from age, resting BP, glycemic status, ECG, peak HR, ST depression,
    exercise angina, and fluoroscopic vessel burden.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    fasting_bs = int(patient.get("fasting_bs", 0) or 0)
    resting_ecg = int(patient.get("resting_ecg", 0) or 0)
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    ca = max(0, int(patient.get("ca", 0) or 0))

    pac_ml_per_mmhg = round(
        max(
            1.2,
            min(
                6.5,
                5.4
                - max(0.0, age - 30.0) * 0.04
                - max(0.0, resting_bp - 118.0) * 0.025
                - (0.45 if fasting_bs == 1 else 0.0)
                - (0.40 if resting_ecg >= 1 else 0.0)
                - oldpeak * 0.35
                - (0.45 if exercise_angina == 1 else 0.0)
                - ca * 0.35
                + max(-0.3, min(0.5, (max_hr - 145.0) * 0.01)),
            ),
        ),
        2,
    )

    pvr_wood_units = round(
        max(
            0.8,
            min(
                6.0,
                1.1
                + (5.8 - pac_ml_per_mmhg) * 0.75
                + (0.35 if exercise_angina == 1 else 0.0)
                + ca * 0.20,
            ),
        ),
        2,
    )

    rv_pa_coupling_index = round(
        max(
            0.35,
            min(
                2.0,
                ((pac_ml_per_mmhg - 1.2) / 5.3) * 1.1
                + (1.0 - (pvr_wood_units - 0.8) / 5.2) * 0.65
                + 0.25,
            ),
        ),
        2,
    )

    if pvr_wood_units >= 3.2 or rv_pa_coupling_index < 0.8:
        tier = "ELEVATED_PULMONARY_RESISTANCE"
        guidance = "Markedly reduced estimated pulmonary arterial capacitance and elevated PVR proxy (>= 3.2 Wood units); prioritize Doppler pulmonary pressure estimation and RV-PA coupling evaluation."
    elif pvr_wood_units >= 2.1 or rv_pa_coupling_index < 1.25:
        tier = "BORDERLINE_PULMONARY_LOAD"
        guidance = "Intermediate pulmonary vascular stiffness and mild RV afterload elevation; optimize systemic blood pressure, volume balance, and exercise tolerance tracking."
    else:
        tier = "PRESERVED_PULMONARY_CAPACITANCE"
        guidance = "Preserved estimated pulmonary arterial compliance, low vascular resistance, and balanced RV-PA coupling."

    return {
        "pac_ml_per_mmhg": pac_ml_per_mmhg,
        "pvr_wood_units": pvr_wood_units,
        "rv_pa_coupling_index": rv_pa_coupling_index,
        "pulmonary_vascular_tier": tier,
        "clinical_guidance": guidance,
    }


def compute_cardiac_power_output_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates peak cardiac power output proxy (CPO, Watts), estimated cardiac index
    (L/min/m^2 proxy), and hemodynamic power reserve ratio from resting BP, peak HR,
    age, ST depression, exercise angina, resting ECG, and fluoroscopic vessel burden.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    resting_ecg = int(patient.get("resting_ecg", 0) or 0)
    ca = max(0, int(patient.get("ca", 0) or 0))

    # Mean arterial pressure proxy bounded to physiological range
    map_proxy = min(140.0, max(65.0, resting_bp * 0.78))
    # Stroke volume & cardiac output reserve proxy (L/min)
    stroke_vol_ml = max(
        35.0,
        min(
            95.0,
            78.0
            - max(0.0, age - 35.0) * 0.25
            - oldpeak * 5.0
            - (7.0 if exercise_angina == 1 else 0.0)
            - (4.5 if resting_ecg >= 1 else 0.0)
            - ca * 5.5,
        ),
    )
    cardiac_output_l_min = round(
        max(2.5, min(14.5, (stroke_vol_ml * max_hr) / 1000.0)),
        2,
    )
    cardiac_index_l_min_m2 = round(cardiac_output_l_min / 1.85, 2)
    cardiac_power_watts = round(
        max(0.4, min(3.8, (map_proxy * cardiac_output_l_min) / 451.0)),
        2,
    )
    power_reserve_ratio = round(
        max(0.25, min(1.5, cardiac_power_watts / 2.2)),
        2,
    )

    if cardiac_power_watts < 1.15 or power_reserve_ratio < 0.55:
        tier = "SEVERE_PUMP_FAILURE"
        guidance = "Markedly depressed estimated cardiac power output (< 1.15 W) and low hemodynamic power reserve; prioritize urgent echocardiographic LVEF and shock-risk evaluation."
    elif cardiac_power_watts < 1.75 or power_reserve_ratio < 0.80:
        tier = "REDUCED_POWER_RESERVE"
        guidance = "Moderately reduced cardiac power reserve under stress; optimize afterload control, chronotropic tolerance, and guideline-directed therapy."
    else:
        tier = "PRESERVED_CARDIAC_POWER"
        guidance = "Preserved estimated cardiac power output and robust hemodynamic pumping reserve."

    return {
        "map_proxy_mmhg": round(map_proxy, 1),
        "cardiac_output_l_min": cardiac_output_l_min,
        "cardiac_index_l_min_m2": cardiac_index_l_min_m2,
        "cardiac_power_watts": cardiac_power_watts,
        "power_reserve_ratio": power_reserve_ratio,
        "cardiac_power_tier": tier,
        "clinical_guidance": guidance,
    }


def compute_right_ventricular_strain_profile(patient: Dict[str, Any]) -> Dict[str, Any]:
    """
    Estimates right-ventricular free-wall longitudinal strain proxy (RVFWS %, negative
    shortening convention), tricuspid annular plane systolic excursion (TAPSE proxy, mm),
    and RV afterload reserve ratio from age, resting BP, peak HR, ST depression,
    exercise angina, resting ECG, and fluoroscopic vessel burden.
    """
    age = max(18.0, float(patient.get("age", 50) or 50))
    resting_bp = max(80.0, float(patient.get("resting_bp", 120) or 120))
    max_hr = max(50.0, float(patient.get("max_hr", 150) or 150))
    oldpeak = max(0.0, float(patient.get("oldpeak", 0.0) or 0.0))
    exercise_angina = int(patient.get("exercise_angina", 0) or 0)
    resting_ecg = int(patient.get("resting_ecg", 0) or 0)
    ca = max(0, int(patient.get("ca", 0) or 0))

    rvfws_pct = round(
        max(
            -30.0,
            min(
                -10.0,
                -25.5
                + max(0.0, age - 35.0) * 0.08
                + max(0.0, resting_bp - 125.0) * 0.04
                + oldpeak * 1.45
                + (2.1 if exercise_angina == 1 else 0.0)
                + (1.2 if resting_ecg >= 1 else 0.0)
                + ca * 1.65
                - max(-1.5, min(2.0, (max_hr - 145.0) * 0.04)),
            ),
        ),
        1,
    )

    tapse_proxy_mm = round(
        max(
            11.0,
            min(
                27.0,
                14.0 + (abs(rvfws_pct) - 10.0) * 0.62,
            ),
        ),
        1,
    )

    rv_afterload_reserve = round(
        max(
            0.25,
            min(
                1.35,
                ((abs(rvfws_pct) - 10.0) / 18.0) * 0.75 + ((tapse_proxy_mm - 11.0) / 16.0) * 0.45 + 0.10,
            ),
        ),
        2,
    )

    if rvfws_pct > -17.0 or tapse_proxy_mm < 17.0:
        tier = "SEVERE_RV_DYSFUNCTION"
        guidance = "Markedly attenuated estimated RV free-wall longitudinal strain (> -17%) and depressed TAPSE proxy (< 17 mm); prioritize dedicated right-heart echocardiography and pulmonary pressure screening."
    elif rvfws_pct > -21.0 or tapse_proxy_mm < 20.5:
        tier = "BORDERLINE_RV_STRAIN"
        guidance = "Borderline right-ventricular longitudinal mechanics; monitor RV-PA coupling, volume status, and exercise capacity."
    else:
        tier = "PRESERVED_RV_FUNCTION"
        guidance = "Preserved estimated right-ventricular free-wall strain and systolic excursion reserve."

    return {
        "rvfws_pct": rvfws_pct,
        "tapse_proxy_mm": tapse_proxy_mm,
        "rv_afterload_reserve": rv_afterload_reserve,
        "rv_strain_tier": tier,
        "clinical_guidance": guidance,
    }








