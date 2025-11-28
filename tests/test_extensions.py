"""
Tests for Extension Features

These tests cover the additional features I implemented beyond the core requirements:
1. min_quality parameter for ingest_data() - filters readings by quality level
2. detect_correlated_anomalies() - finds when multiple sensors spike together

Run with: pytest tests/test_extensions.py -v
"""

import pytest
import pandas as pd
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add src to path (same as test_exposed.py)
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_processing import ingest_data, detect_anomalies, detect_correlated_anomalies


# =============================================================================
# TEST DATA FIXTURES
# =============================================================================

@pytest.fixture
def mixed_quality_data():
    """Data with 3 readings of each quality level (GOOD, UNCERTAIN, BAD)."""
    return pd.DataFrame({
        "timestamp": [datetime.now() + timedelta(seconds=i) for i in range(9)],
        "sensor": ["temperature"] * 9,
        "value": [65.0 + i for i in range(9)],
        "unit": ["°C"] * 9,
        "quality": ["GOOD"] * 3 + ["UNCERTAIN"] * 3 + ["BAD"] * 3,
    })


@pytest.fixture
def multi_sensor_data():
    """Data with two sensors that have anomalies at the same time."""
    base_time = datetime.now()
    timestamps = [base_time + timedelta(seconds=i) for i in range(10)]
    
    return pd.DataFrame({
        "timestamp": timestamps * 2,
        "sensor": ["temperature"] * 10 + ["pressure"] * 10,
        # Both sensors spike at index 5 (same timestamp)
        "value": (
            [65.0] * 5 + [200.0] + [65.0] * 4 +  # temp spike
            [101.0] * 5 + [300.0] + [101.0] * 4   # pressure spike
        ),
        "unit": ["°C"] * 10 + ["kPa"] * 10,
        "quality": ["GOOD"] * 20,
    })


# =============================================================================
# TESTS FOR min_quality PARAMETER
# =============================================================================

class TestMinQualityFiltering:
    """Tests for the min_quality parameter in ingest_data()."""
    
    def test_none_keeps_all_readings(self, mixed_quality_data):
        """When min_quality is None (default), all readings are kept."""
        result = ingest_data([mixed_quality_data], min_quality=None)
        assert len(result) == 9  # All 9 readings kept
    
    def test_good_keeps_only_good(self, mixed_quality_data):
        """min_quality='GOOD' keeps only GOOD quality readings."""
        result = ingest_data([mixed_quality_data], min_quality="GOOD")
        assert len(result) == 3
        assert all(result["quality"] == "GOOD")
    
    def test_uncertain_keeps_good_and_uncertain(self, mixed_quality_data):
        """min_quality='UNCERTAIN' keeps GOOD and UNCERTAIN, filters out BAD."""
        result = ingest_data([mixed_quality_data], min_quality="UNCERTAIN")
        assert len(result) == 6
        assert "BAD" not in result["quality"].values
    
    def test_invalid_value_raises_error(self, mixed_quality_data):
        """Invalid min_quality value raises ValueError with clear message."""
        with pytest.raises(ValueError, match="must be 'GOOD', 'UNCERTAIN', or None"):
            ingest_data([mixed_quality_data], min_quality="INVALID")
    
    def test_empty_after_filter_raises_error(self):
        """If filtering removes all data, raise ValueError."""
        # Data with only BAD quality
        bad_only = pd.DataFrame({
            "timestamp": [datetime.now()],
            "sensor": ["temperature"],
            "value": [65.0],
            "unit": ["°C"],
            "quality": ["BAD"],
        })
        with pytest.raises(ValueError, match="No readings remain"):
            ingest_data([bad_only], min_quality="GOOD")


# =============================================================================
# TESTS FOR detect_correlated_anomalies()
# =============================================================================

class TestCorrelatedAnomalies:
    """Tests for the detect_correlated_anomalies() function."""
    
    def test_finds_correlated_events(self, multi_sensor_data):
        """Detects when multiple sensors are anomalous at the same time."""
        # Run anomaly detection on both sensors
        data = ingest_data([multi_sensor_data])
        data = detect_anomalies(data, "temperature", method="zscore", threshold=2.0)
        data = detect_anomalies(data, "pressure", method="zscore", threshold=2.0)
        
        # Find correlated anomalies
        correlated = detect_correlated_anomalies(data, time_tolerance="1s")
        
        assert len(correlated) == 1  # One correlated event
        assert correlated.iloc[0]["sensor_count"] == 2
        assert set(correlated.iloc[0]["sensors"]) == {"temperature", "pressure"}
    
    def test_no_anomalies_returns_empty(self):
        """Returns empty DataFrame when there are no anomalies."""
        data = pd.DataFrame({
            "timestamp": [datetime.now()],
            "sensor": ["temperature"],
            "value": [65.0],
            "unit": ["°C"],
            "quality": ["GOOD"],
            "is_anomaly": [False],
            "anomaly_score": [0.0],
        })
        result = detect_correlated_anomalies(data)
        assert len(result) == 0
    
    def test_single_sensor_not_correlated(self):
        """Single sensor anomaly is not considered correlated."""
        data = pd.DataFrame({
            "timestamp": [datetime.now()],
            "sensor": ["temperature"],
            "value": [200.0],
            "unit": ["°C"],
            "quality": ["GOOD"],
            "is_anomaly": [True],
            "anomaly_score": [5.0],
        })
        result = detect_correlated_anomalies(data, min_sensors=2)
        assert len(result) == 0  # Not correlated because only one sensor
    
    def test_min_sensors_must_be_at_least_two(self, multi_sensor_data):
        """min_sensors less than 2 raises ValueError."""
        data = ingest_data([multi_sensor_data])
        data["is_anomaly"] = False
        data["anomaly_score"] = 0.0
        
        with pytest.raises(ValueError, match="min_sensors must be at least 2"):
            detect_correlated_anomalies(data, min_sensors=1)
    
    def test_missing_is_anomaly_column_raises_error(self):
        """Data without is_anomaly column raises helpful error."""
        data = pd.DataFrame({
            "timestamp": [datetime.now()],
            "sensor": ["temperature"],
            "value": [65.0],
        })
        with pytest.raises(ValueError, match="Run detect_anomalies"):
            detect_correlated_anomalies(data)
    
    def test_time_tolerance_groups_nearby_events(self):
        """Events within time_tolerance are grouped together."""
        base_time = datetime.now()
        
        # Two sensors with anomalies 2 seconds apart
        data = pd.DataFrame({
            "timestamp": [base_time, base_time + timedelta(seconds=2)],
            "sensor": ["temperature", "pressure"],
            "value": [200.0, 300.0],
            "unit": ["°C", "kPa"],
            "quality": ["GOOD", "GOOD"],
            "is_anomaly": [True, True],
            "anomaly_score": [5.0, 5.0],
        })
        
        # With 1 second tolerance, they are NOT correlated
        result_1s = detect_correlated_anomalies(data, time_tolerance="1s")
        assert len(result_1s) == 0
        
        # With 5 second tolerance, they ARE correlated
        result_5s = detect_correlated_anomalies(data, time_tolerance="5s")
        assert len(result_5s) == 1

