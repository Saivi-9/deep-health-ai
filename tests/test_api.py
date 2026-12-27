"""
Unit Tests for Deep Health AI FastAPI REST Endpoints
-----------------------------------------------------
Verifies API routes, request validation, and response schemas using Starlette/HTTPX TestClient.
"""

from io import BytesIO
import pytest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from src.api.app import app

client = TestClient(app)


def test_health_check_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "HEALTHY"
    assert "service" in data
    assert "models_loaded" in data


def test_models_metadata_endpoint():
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "vision" in data
    assert "ecg" in data
    assert data["vision"]["trainable_parameters"] > 0
    assert data["ecg"]["trainable_parameters"] > 0


def test_vision_diagnose_valid_image():
    # Create a small in-memory 128x128 grayscale test image
    img = Image.fromarray((np.random.rand(128, 128) * 255).astype(np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/v1/vision/diagnose?mc_samples=10",
        files={"file": ("test_xray.png", buf, "image/png")}
    )
    assert response.status_code == 200
    data = response.json()
    assert "diagnosis" in data
    assert "confidence" in data
    assert "uncertainty" in data
    assert "severity" in data
    assert data["gradcam_available"] is True
    assert 0.0 <= data["confidence"] <= 1.0


def test_vision_diagnose_invalid_file_type():
    buf = BytesIO(b"not an image file content")
    response = client.post(
        "/v1/vision/diagnose",
        files={"file": ("notes.txt", buf, "text/plain")}
    )
    assert response.status_code == 400


def test_ecg_screen_valid_signal():
    # Generate 256-sample synthetic sine signal
    signal = (np.sin(np.linspace(0, 4 * np.pi, 256))).tolist()
    payload = {
        "signal": signal,
        "sampling_rate_hz": 250,
        "threshold_override": 0.015
    }
    response = client.post("/v1/ecg/screen", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "diagnosis" in data
    assert "is_anomaly" in data
    assert "reconstruction_mse" in data
    assert "telemetry" in data
    assert data["decision_threshold"] == 0.015
    assert data["telemetry"]["heart_rate_bpm"] > 0


def test_ecg_screen_too_short():
    payload = {"signal": [0.1, 0.2]}
    response = client.post("/v1/ecg/screen", json=payload)
    assert response.status_code == 400


def test_system_diagnostics_endpoint():
    response = client.get("/v1/system/diagnostics")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("READY", "DEGRADED")
    assert "device" in data
    assert "torch_version" in data
    assert data["checkpoints_total"] == 9
    assert isinstance(data["checkpoints"], list)
    assert "datasets_available" in data


def test_clinical_biomarker_reference_endpoint():
    response = client.get("/v1/clinical/biomarker-reference")
    assert response.status_code == 200
    data = response.json()
    assert data["total_pipeline_biomarkers"] == 20
    assert data["raw_feature_count"] == 11
    assert data["engineered_feature_count"] == 9
    assert len(data["reference_ranges"]) >= 7


def test_clinical_biomarker_audit_endpoint():
    payload = {
        "age": 64,
        "sex": 1,
        "chest_pain_type": 3,
        "resting_bp": 165,
        "cholesterol": 265,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 112,
        "exercise_angina": 1,
        "oldpeak": 2.6,
        "st_slope": 2,
        "ca": 2,
        "thal": 3,
    }
    response = client.post("/v1/clinical/biomarker-audit", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["overall_audit_status"] == "CRITICAL_FINDINGS"
    assert data["abnormal_biomarker_count"] >= 5
    flagged_names = {f["feature"] for f in data["flagged_biomarkers"]}
    assert "resting_bp" in flagged_names
    assert "oldpeak" in flagged_names
    assert len(data["engineered_biomarkers"]) == 9


def test_ecg_clinical_summary_endpoint():
    signal = (np.sin(np.linspace(0, 4 * np.pi, 256))).tolist()
    response = client.post(
        "/v1/ecg/clinical-summary",
        json={"signal": signal, "sampling_rate_hz": 250, "threshold_override": 0.015},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["urgency_tier"] in (
        "CRITICAL_ELECTROPHYSIOLOGY",
        "ELEVATED_CONDUCTION_RISK",
        "ROUTINE_SINUS_MONITORING",
    )
    assert isinstance(data["clinical_findings"], list)
    assert len(data["clinical_findings"]) >= 1
    assert "telemetry" in data


def test_clinical_cardiovascular_profile_endpoint():
    payload = {
        "age": 58,
        "sex": 1,
        "chest_pain_type": 2,
        "resting_bp": 158,
        "cholesterol": 255,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 124,
        "exercise_angina": 1,
        "oldpeak": 2.2,
        "st_slope": 2,
        "ca": 2,
        "thal": 3,
    }
    response = client.post("/v1/clinical/cardiovascular-profile", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["chronological_age"] == 58
    assert data["estimated_vascular_age"] > 58.0
    assert data["vascular_age_acceleration_years"] >= 15.0
    assert data["risk_category"] == "VERY_HIGH_CARDIOVASCULAR_RISK"
    assert len(data["preventive_recommendations"]) >= 3


def test_clinical_ischemic_burden_endpoint():
    payload = {
        "age": 62,
        "sex": 1,
        "chest_pain_type": 3,
        "resting_bp": 152,
        "cholesterol": 248,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 118,
        "exercise_angina": 1,
        "oldpeak": 2.4,
        "st_slope": 2,
        "ca": 2,
        "thal": 3,
    }
    response = client.post("/v1/clinical/ischemic-burden", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["duke_treadmill_score"] <= -11.0
    assert data["ischemic_burden_index"] >= 10.0
    assert data["fluoroscopic_vessels_involved"] == 2
    assert data["ischemia_severity_tier"] == "SEVERE_MYOCARDIAL_ISCHEMIA"
    assert "coronary angiography" in data["recommended_workup"]


def test_clinical_cardiometabolic_index_endpoint():
    payload = {
        "age": 60,
        "sex": 1,
        "chest_pain_type": 2,
        "resting_bp": 156,
        "cholesterol": 262,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 122,
        "exercise_angina": 1,
        "oldpeak": 1.8,
        "st_slope": 2,
        "ca": 1,
        "thal": 3,
    }
    response = client.post("/v1/clinical/cardiometabolic-index", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["metabolic_risk_factors_count"] == 4
    assert data["atherogenic_lipid_ratio_est"] > 5.0
    assert data["cardiometabolic_index_score"] >= 7.5
    assert data["syndrome_tier"] == "HIGH_CARDIOMETABOLIC_RISK"
    assert "lipid-lowering" in data["clinical_guidance"]


def test_clinical_chronotropic_reserve_endpoint():
    payload = {
        "age": 60,
        "sex": 1,
        "chest_pain_type": 3,
        "resting_bp": 148,
        "cholesterol": 240,
        "fasting_bs": 0,
        "resting_ecg": 1,
        "max_hr": 112,
        "exercise_angina": 1,
        "oldpeak": 2.0,
        "st_slope": 2,
        "ca": 1,
        "thal": 3,
    }
    response = client.post("/v1/clinical/chronotropic-reserve", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["age_predicted_max_hr_bpm"] == 160.0
    assert data["pct_predicted_max_hr"] == 70.0
    assert data["chronotropic_incompetence"] is True
    assert data["ischemic_co_limitation"] is True
    assert data["chronotropic_status"] == "SEVERE_CHRONOTROPIC_INCOMPETENCE"


def test_clinical_vascular_stiffness_endpoint():
    payload = {
        "age": 66,
        "sex": 1,
        "chest_pain_type": 3,
        "resting_bp": 168,
        "cholesterol": 255,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 118,
        "exercise_angina": 1,
        "oldpeak": 1.8,
        "st_slope": 2,
        "ca": 1,
        "thal": 3,
    }
    response = client.post("/v1/clinical/vascular-stiffness", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["resting_systolic_bp_mmhg"] == 168.0
    assert data["estimated_pulse_pressure_mmhg"] >= 60.0
    assert data["mean_arterial_pressure_mmhg"] > 90.0
    assert data["arterial_compliance_tier"] == "HIGH_ARTERIAL_STIFFNESS"


def test_clinical_myocardial_supply_demand_endpoint():
    payload = {
        "age": 65,
        "sex": 1,
        "chest_pain_type": 3,
        "resting_bp": 166,
        "cholesterol": 250,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 162,
        "exercise_angina": 1,
        "oldpeak": 2.4,
        "st_slope": 2,
        "ca": 2,
        "thal": 3,
    }
    response = client.post("/v1/clinical/myocardial-supply-demand", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["subendocardial_viability_ratio"] < 0.75
    assert data["diastolic_perfusion_time_ms"] >= 80.0
    assert data["rate_pressure_product_k"] > 20.0
    assert data["supply_demand_tier"] == "CRITICAL_SUBENDOCARDIAL_ISCHEMIA"


def test_clinical_coronary_perfusion_pressure_endpoint():
    critical_payload = {
        "age": 68,
        "sex": 1,
        "chest_pain_type": 3,
        "resting_bp": 110,
        "cholesterol": 250,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 155,
        "exercise_angina": 1,
        "oldpeak": 2.6,
        "st_slope": 2,
        "ca": 2,
        "thal": 3,
    }
    res_crit = client.post("/v1/clinical/coronary-perfusion-pressure", json=critical_payload)
    assert res_crit.status_code == 200
    crit = res_crit.json()
    assert crit["coronary_perfusion_pressure_mmhg"] < 50.0
    assert crit["estimated_lvedp_mmhg"] >= 25.0
    assert crit["perfusion_tier"] == "CRITICAL_CORONARY_HYPOPERFUSION"

    healthy_payload = {
        "age": 38,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 124,
        "cholesterol": 175,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 135,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_ok = client.post("/v1/clinical/coronary-perfusion-pressure", json=healthy_payload)
    assert res_ok.status_code == 200
    ok = res_ok.json()
    assert ok["coronary_perfusion_pressure_mmhg"] >= 62.0
    assert ok["perfusion_tier"] == "ADEQUATE_CORONARY_PERFUSION"


def test_clinical_autonomic_recovery_endpoint():
    blunted_payload = {
        "age": 65,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 162,
        "cholesterol": 248,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 108,
        "exercise_angina": 1,
        "oldpeak": 2.4,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_blunted = client.post("/v1/clinical/autonomic-recovery", json=blunted_payload)
    assert res_blunted.status_code == 200
    d1 = res_blunted.json()
    assert d1["age_predicted_max_hr_bpm"] == 155.0
    assert d1["estimated_hrr_1min_bpm"] < 12.0
    assert d1["autonomic_balance_index"] < 45.0
    assert d1["autonomic_recovery_tier"] == "SEVERELY_BLUNTED_HR_RECOVERY"

    preserved_payload = {
        "age": 36,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 116,
        "cholesterol": 178,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 178,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_ok = client.post("/v1/clinical/autonomic-recovery", json=preserved_payload)
    assert res_ok.status_code == 200
    d2 = res_ok.json()
    assert d2["estimated_hrr_1min_bpm"] >= 18.0
    assert d2["autonomic_balance_index"] >= 65.0
    assert d2["autonomic_recovery_tier"] == "PRESERVED_AUTONOMIC_RECOVERY"


def test_clinical_ventricular_workload_reserve_endpoint():
    strain_payload = {
        "age": 67,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 168,
        "cholesterol": 255,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 112,
        "exercise_angina": 1,
        "oldpeak": 2.5,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_strain = client.post("/v1/clinical/ventricular-workload-reserve", json=strain_payload)
    assert res_strain.status_code == 200
    s1 = res_strain.json()
    assert s1["mvo2_proxy_ml_per_100g_min"] > 4.0
    assert s1["lv_workload_strain_index"] >= 55.0
    assert s1["cardiac_reserve_headroom_pct"] <= 45.0
    assert s1["ventricular_workload_tier"] == "CRITICAL_VENTRICULAR_STRAIN"

    preserved_payload = {
        "age": 35,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 114,
        "cholesterol": 172,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 168,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_ok = client.post("/v1/clinical/ventricular-workload-reserve", json=preserved_payload)
    assert res_ok.status_code == 200
    s2 = res_ok.json()
    assert s2["lv_workload_strain_index"] < 30.0
    assert s2["cardiac_reserve_headroom_pct"] > 70.0
    assert s2["ventricular_workload_tier"] == "PRESERVED_VENTRICULAR_RESERVE"


def test_clinical_coronary_plaque_risk_endpoint():
    extensive_payload = {
        "age": 68,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 162,
        "cholesterol": 268,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 118,
        "exercise_angina": 1,
        "oldpeak": 2.4,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_ext = client.post("/v1/clinical/coronary-plaque-risk", json=extensive_payload)
    assert res_ext.status_code == 200
    p1 = res_ext.json()
    assert p1["estimated_cac_score_agatston"] >= 400.0
    assert p1["multi_vessel_involvement"] is True
    assert p1["fluoroscopic_vessels_involved"] == 2
    assert p1["plaque_risk_tier"] == "EXTENSIVE_CORONARY_PLAQUE"

    minimal_payload = {
        "age": 34,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 114,
        "cholesterol": 172,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 170,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_min = client.post("/v1/clinical/coronary-plaque-risk", json=minimal_payload)
    assert res_min.status_code == 200
    p2 = res_min.json()
    assert p2["estimated_cac_score_agatston"] < 100.0
    assert p2["multi_vessel_involvement"] is False
    assert p2["plaque_risk_tier"] == "MINIMAL_PLAQUE_BURDEN"


def test_clinical_diastolic_stiffness_endpoint():
    stiff_payload = {
        "age": 72,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 168,
        "cholesterol": 250,
        "fasting_bs": 1,
        "resting_ecg": 2,
        "max_hr": 108,
        "exercise_angina": 1,
        "oldpeak": 2.2,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_high = client.post("/v1/clinical/diastolic-stiffness", json=stiff_payload)
    assert res_high.status_code == 200
    d1 = res_high.json()
    assert d1["estimated_e_eprime_ratio"] >= 14.0
    assert d1["relaxation_impairment_index"] >= 65.0
    assert d1["diastolic_compliance_tier"] == "ELEVATED_FILLING_PRESSURE_HFPEF_RISK"

    normal_payload = {
        "age": 32,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 112,
        "cholesterol": 170,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 176,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_ok = client.post("/v1/clinical/diastolic-stiffness", json=normal_payload)
    assert res_ok.status_code == 200
    d2 = res_ok.json()
    assert d2["estimated_e_eprime_ratio"] < 10.0
    assert d2["diastolic_compliance_tier"] == "NORMAL_DIASTOLIC_COMPLIANCE"


def test_clinical_ventricular_arterial_coupling_endpoint():
    uncoupled_payload = {
        "age": 70,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 172,
        "cholesterol": 260,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 106,
        "exercise_angina": 1,
        "oldpeak": 2.6,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_high = client.post("/v1/clinical/ventricular-arterial-coupling", json=uncoupled_payload)
    assert res_high.status_code == 200
    c1 = res_high.json()
    assert c1["ea_proxy_mmhg_per_ml"] > c1["ees_proxy_mmhg_per_ml"]
    assert c1["va_coupling_ratio"] >= 1.45
    assert c1["va_coupling_tier"] == "SEVERE_VA_UNCOUPLING"

    optimal_payload = {
        "age": 34,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 114,
        "cholesterol": 175,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 174,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_ok = client.post("/v1/clinical/ventricular-arterial-coupling", json=optimal_payload)
    assert res_ok.status_code == 200
    c2 = res_ok.json()
    assert c2["va_coupling_ratio"] < 1.1
    assert c2["mechanical_efficiency_pct"] >= 62.0
    assert c2["va_coupling_tier"] == "OPTIMAL_VA_COUPLING"


def test_clinical_aortic_wave_reflection_endpoint():
    stiff_payload = {
        "age": 72,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 168,
        "cholesterol": 265,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 110,
        "exercise_angina": 1,
        "oldpeak": 2.4,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_high = client.post("/v1/clinical/aortic-wave-reflection", json=stiff_payload)
    assert res_high.status_code == 200
    w1 = res_high.json()
    assert w1["aortic_pwv_m_per_s"] >= 10.5
    assert w1["augmentation_index_pct"] >= 35.0
    assert w1["wave_reflection_tier"] == "MARKED_AORTIC_STIFFENING"

    elastic_payload = {
        "age": 30,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 112,
        "cholesterol": 170,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 180,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_ok = client.post("/v1/clinical/aortic-wave-reflection", json=elastic_payload)
    assert res_ok.status_code == 200
    w2 = res_ok.json()
    assert w2["aortic_pwv_m_per_s"] < 8.2
    assert w2["pp_amplification_ratio"] > 1.3
    assert w2["wave_reflection_tier"] == "PRESERVED_AORTIC_ELASTICITY"


def test_clinical_microvascular_resistance_endpoint():
    dysfunction_payload = {
        "age": 70,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 168,
        "cholesterol": 265,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 108,
        "exercise_angina": 1,
        "oldpeak": 2.5,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_high = client.post("/v1/clinical/microvascular-resistance", json=dysfunction_payload)
    assert res_high.status_code == 200
    m1 = res_high.json()
    assert m1["imr_proxy_units"] >= 35.0
    assert m1["cfr_proxy_ratio"] < 2.0
    assert m1["microvascular_dysfunction_index"] >= 65.0
    assert m1["microvascular_tier"] == "SEVERE_MICROVASCULAR_DYSFUNCTION"

    preserved_payload = {
        "age": 32,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 112,
        "cholesterol": 172,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 178,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_ok = client.post("/v1/clinical/microvascular-resistance", json=preserved_payload)
    assert res_ok.status_code == 200
    m2 = res_ok.json()
    assert m2["imr_proxy_units"] < 25.0
    assert m2["cfr_proxy_ratio"] >= 2.4
    assert m2["microvascular_tier"] == "PRESERVED_MICROVASCULAR_FLOW"


def test_clinical_myocardial_oxygen_efficiency_endpoint():
    impaired_payload = {
        "age": 72,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 172,
        "cholesterol": 265,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 106,
        "exercise_angina": 1,
        "oldpeak": 2.8,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_low = client.post("/v1/clinical/myocardial-oxygen-efficiency", json=impaired_payload)
    assert res_low.status_code == 200
    e1 = res_low.json()
    assert e1["sevr_proxy_ratio"] < 1.10
    assert e1["mme_proxy_pct"] < 18.0
    assert e1["oxygen_efficiency_score"] < 30.0
    assert e1["efficiency_tier"] == "IMPAIRED_OXYGEN_EFFICIENCY"
    assert "timestamp" in e1

    optimal_payload = {
        "age": 30,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 110,
        "cholesterol": 170,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 182,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_opt = client.post("/v1/clinical/myocardial-oxygen-efficiency", json=optimal_payload)
    assert res_opt.status_code == 200
    e2 = res_opt.json()
    assert e2["sevr_proxy_ratio"] >= 1.35
    assert e2["mme_proxy_pct"] >= 24.0
    assert e2["oxygen_efficiency_score"] >= 75.0
    assert e2["efficiency_tier"] == "OPTIMAL_MYOCARDIAL_EFFICIENCY"


def test_clinical_coronary_collateral_reserve_endpoint():
    poor_payload = {
        "age": 74,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 170,
        "cholesterol": 280,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 102,
        "exercise_angina": 1,
        "oldpeak": 3.0,
        "st_slope": 3,
        "ca": 3,
        "thal": 3,
    }
    res_poor = client.post("/v1/clinical/coronary-collateral-reserve", json=poor_payload)
    assert res_poor.status_code == 200
    c1 = res_poor.json()
    assert c1["cfi_proxy"] < 0.18
    assert c1["collateral_recruitment_score"] < 40.0
    assert c1["collateral_reserve_tier"] == "POOR_COLLATERAL_RESERVE"
    assert "timestamp" in c1

    robust_payload = {
        "age": 32,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 112,
        "cholesterol": 175,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 184,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_robust = client.post("/v1/clinical/coronary-collateral-reserve", json=robust_payload)
    assert res_robust.status_code == 200
    c2 = res_robust.json()
    assert c2["cfi_proxy"] >= 0.27
    assert c2["collateral_recruitment_score"] >= 68.0
    assert c2["collateral_reserve_tier"] == "ROBUST_COLLATERAL_RESERVE"


def test_clinical_baroreflex_sensitivity_endpoint():
    impaired_payload = {
        "age": 74,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 172,
        "cholesterol": 285,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 100,
        "exercise_angina": 1,
        "oldpeak": 2.8,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_impaired = client.post("/v1/clinical/baroreflex-sensitivity", json=impaired_payload)
    assert res_impaired.status_code == 200
    b1 = res_impaired.json()
    assert b1["brs_ms_per_mmhg"] < 6.5
    assert b1["vagal_tone_index"] < 38.0
    assert b1["bp_variability_risk"] >= 60.0
    assert b1["baroreflex_tier"] == "IMPAIRED_BAROREFLEX_SENSITIVITY"
    assert "timestamp" in b1

    preserved_payload = {
        "age": 30,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 112,
        "cholesterol": 175,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 185,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_preserved = client.post("/v1/clinical/baroreflex-sensitivity", json=preserved_payload)
    assert res_preserved.status_code == 200
    b2 = res_preserved.json()
    assert b2["brs_ms_per_mmhg"] >= 12.0
    assert b2["vagal_tone_index"] >= 65.0
    assert b2["baroreflex_tier"] == "PRESERVED_BAROREFLEX_SENSITIVITY"


def test_clinical_endothelial_shear_stress_endpoint():
    proatherogenic_payload = {
        "age": 74,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 172,
        "cholesterol": 285,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 100,
        "exercise_angina": 1,
        "oldpeak": 2.8,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_low = client.post("/v1/clinical/endothelial-shear-stress", json=proatherogenic_payload)
    assert res_low.status_code == 200
    e1 = res_low.json()
    assert e1["wall_shear_stress_dyne_cm2"] < 11.0
    assert e1["flow_mediated_dilation_pct"] < 4.5
    assert e1["no_bioavailability_index"] < 38.0
    assert e1["endothelial_shear_tier"] == "PROATHEROGENIC_LOW_SHEAR"
    assert "timestamp" in e1

    protective_payload = {
        "age": 30,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 112,
        "cholesterol": 175,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 185,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_high = client.post("/v1/clinical/endothelial-shear-stress", json=protective_payload)
    assert res_high.status_code == 200
    e2 = res_high.json()
    assert e2["wall_shear_stress_dyne_cm2"] >= 16.0
    assert e2["flow_mediated_dilation_pct"] >= 7.0
    assert e2["no_bioavailability_index"] >= 65.0
    assert e2["endothelial_shear_tier"] == "PROTECTIVE_LAMINAR_SHEAR"


def test_clinical_left_ventricular_strain_endpoint():
    impaired_payload = {
        "age": 74,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 172,
        "cholesterol": 285,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 100,
        "exercise_angina": 1,
        "oldpeak": 2.8,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_low = client.post("/v1/clinical/left-ventricular-strain", json=impaired_payload)
    assert res_low.status_code == 200
    s1 = res_low.json()
    assert s1["gls_proxy_pct"] > -14.0
    assert s1["mechanical_dyssynchrony_risk"] >= 62.0
    assert s1["lv_strain_tier"] == "IMPAIRED_LONGITUDINAL_STRAIN"
    assert "timestamp" in s1

    preserved_payload = {
        "age": 30,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 112,
        "cholesterol": 175,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 185,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_high = client.post("/v1/clinical/left-ventricular-strain", json=preserved_payload)
    assert res_high.status_code == 200
    s2 = res_high.json()
    assert s2["gls_proxy_pct"] <= -18.0
    assert s2["myocardial_work_efficiency_pct"] >= 85.0
    assert s2["mechanical_dyssynchrony_risk"] < 35.0
    assert s2["lv_strain_tier"] == "PRESERVED_LONGITUDINAL_STRAIN"


def test_clinical_diastolic_torsion_recoil_endpoint():
    impaired_payload = {
        "age": 74,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 172,
        "cholesterol": 285,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 100,
        "exercise_angina": 1,
        "oldpeak": 2.8,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_low = client.post("/v1/clinical/diastolic-torsion-recoil", json=impaired_payload)
    assert res_low.status_code == 200
    d1 = res_low.json()
    assert d1["untwisting_rate_deg_per_s"] < 65.0
    assert d1["ivrt_proxy_ms"] >= 100.0
    assert d1["recoil_reserve_score"] < 42.0
    assert d1["diastolic_recoil_tier"] == "IMPAIRED_DIASTOLIC_RECOIL"
    assert "timestamp" in d1

    preserved_payload = {
        "age": 30,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 112,
        "cholesterol": 175,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 185,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_high = client.post("/v1/clinical/diastolic-torsion-recoil", json=preserved_payload)
    assert res_high.status_code == 200
    d2 = res_high.json()
    assert d2["untwisting_rate_deg_per_s"] >= 88.0
    assert d2["ivrt_proxy_ms"] < 80.0
    assert d2["recoil_reserve_score"] >= 70.0
    assert d2["diastolic_recoil_tier"] == "PRESERVED_DIASTOLIC_RECOIL"


def test_clinical_pulmonary_arterial_stiffness_endpoint():
    elevated_payload = {
        "age": 74,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 172,
        "cholesterol": 285,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 100,
        "exercise_angina": 1,
        "oldpeak": 2.8,
        "st_slope": 3,
        "ca": 2,
        "thal": 3,
    }
    res_high = client.post("/v1/clinical/pulmonary-arterial-stiffness", json=elevated_payload)
    assert res_high.status_code == 200
    p1 = res_high.json()
    assert p1["pac_ml_per_mmhg"] < 2.2
    assert p1["pvr_wood_units"] >= 3.2
    assert p1["rv_pa_coupling_index"] < 0.8
    assert p1["pulmonary_vascular_tier"] == "ELEVATED_PULMONARY_RESISTANCE"
    assert "timestamp" in p1

    preserved_payload = {
        "age": 30,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 112,
        "cholesterol": 175,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 185,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_low = client.post("/v1/clinical/pulmonary-arterial-stiffness", json=preserved_payload)
    assert res_low.status_code == 200
    p2 = res_low.json()
    assert p2["pac_ml_per_mmhg"] >= 5.0
    assert p2["pvr_wood_units"] < 2.1
    assert p2["rv_pa_coupling_index"] >= 1.25
    assert p2["pulmonary_vascular_tier"] == "PRESERVED_PULMONARY_CAPACITANCE"


def test_clinical_cardiac_power_output_endpoint():
    depressed_payload = {
        "age": 75,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 95,
        "cholesterol": 265,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 82,
        "exercise_angina": 1,
        "oldpeak": 3.0,
        "st_slope": 3,
        "ca": 3,
        "thal": 3,
    }
    res_low = client.post("/v1/clinical/cardiac-power-output", json=depressed_payload)
    assert res_low.status_code == 200
    c1 = res_low.json()
    assert c1["cardiac_power_watts"] < 1.15
    assert c1["power_reserve_ratio"] < 0.55
    assert c1["cardiac_power_tier"] == "SEVERE_PUMP_FAILURE"
    assert "timestamp" in c1

    preserved_payload = {
        "age": 32,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 122,
        "cholesterol": 175,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 182,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_high = client.post("/v1/clinical/cardiac-power-output", json=preserved_payload)
    assert res_high.status_code == 200
    c2 = res_high.json()
    assert c2["cardiac_power_watts"] >= 1.75
    assert c2["power_reserve_ratio"] >= 0.80
    assert c2["cardiac_power_tier"] == "PRESERVED_CARDIAC_POWER"


def test_clinical_right_ventricular_strain_endpoint():
    impaired_payload = {
        "age": 74,
        "sex": 1,
        "chest_pain_type": 1,
        "resting_bp": 152,
        "cholesterol": 265,
        "fasting_bs": 1,
        "resting_ecg": 1,
        "max_hr": 88,
        "exercise_angina": 1,
        "oldpeak": 3.1,
        "st_slope": 3,
        "ca": 3,
        "thal": 3,
    }
    res_low = client.post("/v1/clinical/right-ventricular-strain", json=impaired_payload)
    assert res_low.status_code == 200
    r1 = res_low.json()
    assert r1["rvfws_pct"] > -17.0
    assert r1["tapse_proxy_mm"] < 17.0
    assert r1["rv_strain_tier"] == "SEVERE_RV_DYSFUNCTION"
    assert "timestamp" in r1

    preserved_payload = {
        "age": 31,
        "sex": 0,
        "chest_pain_type": 4,
        "resting_bp": 114,
        "cholesterol": 170,
        "fasting_bs": 0,
        "resting_ecg": 0,
        "max_hr": 182,
        "exercise_angina": 0,
        "oldpeak": 0.0,
        "st_slope": 1,
        "ca": 0,
        "thal": 2,
    }
    res_high = client.post("/v1/clinical/right-ventricular-strain", json=preserved_payload)
    assert res_high.status_code == 200
    r2 = res_high.json()
    assert r2["rvfws_pct"] <= -21.0
    assert r2["tapse_proxy_mm"] >= 20.5
    assert r2["rv_strain_tier"] == "PRESERVED_RV_FUNCTION"










