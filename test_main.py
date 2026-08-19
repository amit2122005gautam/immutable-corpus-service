import pytest
from fastapi.testclient import TestClient
from main import app, calculate_crc32c

client = TestClient(app)

def test_missing_input_400():
    res = client.post("/build-corpus", json={})
    assert res.status_code == 400
    assert res.json() == {"error": "INVALID_INPUT"}

    res2 = client.post("/build-corpus", json={"policy": {}})
    assert res2.status_code == 400
    assert res2.json() == {"error": "INVALID_INPUT"}

def test_valid_minimal_request():
    content_str = '{"id":"r1","entity":"Alpha","eventTime":"2026-01-02T05:30:00+05:30","revision":1,"text":"Sample Text"}\n'
    crc = calculate_crc32c(content_str.encode("utf-8"))
    
    payload = {
        "policy": {
            "minTime": "2026-01-01T00:00:00Z",
            "maxTime": "2026-12-31T23:59:59Z",
            "contaminationThreshold": 0.8
        },
        "objects": [{
            "uri": "gs://mybucket/object1",
            "generation": "123",
            "fetchedGeneration": "123",
            "crc32c": crc,
            "schemaId": "training-v1",
            "content": content_str
        }]
    }
    
    res = client.post("/build-corpus", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "splits" in data
    assert "digests" in data
    assert len(data["rejectedObjects"]) == 0
    assert len(data["rejectedRows"]) == 0
    assert len(data["lineage"]) == 1

def test_object_rejections():
    payload = {
        "policy": {
            "minTime": "2026-01-01T00:00:00Z",
            "maxTime": "2026-12-31T23:59:59Z",
            "contaminationThreshold": 0.8
        },
        "objects": [{
            "uri": "invalid_uri",
            "generation": "abc",
            "fetchedGeneration": "xyz",
            "crc32c": "invalid_crc",
            "schemaId": "wrong-schema",
            "content": "not jsonl"
        }]
    }
    
    res = client.post("/build-corpus", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert len(data["rejectedObjects"]) == 1
    codes = data["rejectedObjects"][0]["reasonCodes"]
    assert "URI_INVALID" in codes
    assert "GENERATION_INVALID" in codes
    assert "GENERATION_MISMATCH" in codes
    assert "CRC32C_INVALID" in codes
    assert "SCHEMA_INVALID" in codes
