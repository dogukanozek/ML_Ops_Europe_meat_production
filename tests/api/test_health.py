"""API tests for root, health, and model-info diagnostic endpoints."""


def test_root_endpoint(client):
    """Test root diagnostic endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "documentation" in data


def test_health_check(client):
    """Test health check confirms model is loaded with correct class count."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["num_classes"] == 37
    assert "xgboost" in data["model_name"]


def test_model_info(client):
    """Test model metadata endpoint."""
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert len(data["feature_names"]) == 16
    assert len(data["classes"]) == 37
    assert "DE" in data["classes"]
    assert "ES" in data["classes"]
