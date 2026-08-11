from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

VALID_SUITE_PAYLOAD = {
    "suite_name": "API Test Suite",
    "version": "1.0",
    "rubric": [
        {
            "name": "Accuracy",
            "definition": "correct",
            "weight": 1.0,
            "min_score": 0.0,
            "max_score": 10.0
        }
    ],
    "cases": [
        {
            "id": "c1",
            "input": "in",
            "system_prompt": "",
            "model_output": "out_a",
            "expected_output": "out_b",
            "criteria": []
        }
    ]
}

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "judgebench"}

def test_validate_suite():
    response = client.post("/api/suites/validate", json=VALID_SUITE_PAYLOAD)
    assert response.status_code == 200
    assert response.json()["status"] == "PASS"

def test_validate_suite_duplicate_ids():
    suite_payload = {
        "suite_name": "API Test Suite",
        "version": "1.0",
        "rubric": [
            {
                "name": "Accuracy",
                "definition": "correct",
                "weight": 1.0,
                "min_score": 0.0,
                "max_score": 10.0
            }
        ],
        "cases": [
            {
                "id": "c1",
                "input": "in",
                "system_prompt": "",
                "model_output": "a",
                "expected_output": "b",
                "criteria": []
            },
            {
                "id": "c1",
                "input": "in2",
                "system_prompt": "",
                "model_output": "c",
                "expected_output": "d",
                "criteria": []
            }
        ]
    }
    response = client.post("/api/suites/validate", json=suite_payload)
    # Pydantic model validator raises a ValueError for duplicate case IDs, which is formatted as a 422 RequestValidationError
    assert response.status_code == 422
    assert "Duplicate case IDs" in str(response.json()["detail"])

def test_run_evaluation():
    response = client.post("/api/evaluations/run", json=VALID_SUITE_PAYLOAD)
    assert response.status_code == 202
    res_json = response.json()
    assert "id" in res_json
    assert res_json["status"] == "running"

def test_list_and_get_evaluations():
    response = client.get("/api/evaluations")
    assert response.status_code == 200
    assert isinstance(response.json(), list)

    response_get = client.get("/api/evaluations/non-existent-id")
    assert response_get.status_code == 404

def test_run_bias():
    payload = {
        "bias_type": "position",
        "suite": VALID_SUITE_PAYLOAD
    }
    response = client.post("/api/bias/run", json=payload)
    assert response.status_code == 202
    assert "id" in response.json()
    assert response.json()["status"] == "running"

def test_list_bias_results():
    response = client.get("/api/bias/results")
    assert response.status_code == 200
    assert isinstance(response.json(), list)

def test_run_validation():
    payload = {
        "suite": VALID_SUITE_PAYLOAD,
        "gold_labels": {"c1": "A"},
        "adversarial_suites": [VALID_SUITE_PAYLOAD],
        "runs": 1
    }
    response = client.post("/api/validation/run", json=payload)
    assert response.status_code == 202
    assert "id" in response.json()

def test_get_report_404():
    response = client.get("/api/reports/non-existent-report-id")
    assert response.status_code == 404
