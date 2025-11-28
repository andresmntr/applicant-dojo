"""
Core Data Processing Functions for FDSE Challenge

CANDIDATE TASK: Implement the three functions below according to their specifications.

These functions form the core of an industrial data processing pipeline.
You will work with real-world challenges like missing data, connection failures,
and noisy sensor readings.

IMPORTANT NOTES:
- Function signatures (names, parameters, return types) must not be changed
- You may add helper functions in this file or create new modules
- Focus on robustness, error handling, and data quality
- Document your assumptions and trade-offs in NOTES.md
- Aim for production-quality code, not just passing tests
"""

from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def _validate_dataframe_structure(df: pd.DataFrame, context: str = "") -> None:
    """Validate that a DataFrame has the expected structure for sensor data."""
    required_columns = {"timestamp", "sensor", "value", "unit", "quality"}
    if not required_columns.issubset(df.columns):
        missing = required_columns - set(df.columns)
        raise ValueError(f"{context}DataFrame missing required columns: {missing}")


def _calculate_zscore(values: pd.Series) -> pd.Series:
    """Calculate z-scores for a series, handling edge cases."""
    mean = values.mean()
    std = values.std()
    
    # Handle zero variance case - all values identical, no anomalies
    if std == 0 or pd.isna(std):
        return pd.Series(0.0, index=values.index)
    
    return ((values - mean) / std).abs()


def _calculate_iqr_score(values: pd.Series, threshold: float) -> Tuple[pd.Series, pd.Series]:
    """Calculate IQR-based anomaly scores and flags."""
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    
    # Handle zero IQR case (all values in same quartile)
    if iqr == 0:
        return (
            pd.Series(False, index=values.index),
            pd.Series(0.0, index=values.index)
        )
    
    lower_bound = q1 - threshold * iqr
    upper_bound = q3 + threshold * iqr
    
    # Calculate how far outside the bounds each value is
    below = (lower_bound - values).clip(lower=0)
    above = (values - upper_bound).clip(lower=0)
    distance_from_bounds = below + above
    
    # Normalize score by IQR for comparability
    anomaly_score = distance_from_bounds / iqr
    is_anomaly = (values < lower_bound) | (values > upper_bound)
    
    return is_anomaly, anomaly_score


def _calculate_rolling_score(
    values: pd.Series, 
    threshold: float,
    window_size: int = 5
) -> Tuple[pd.Series, pd.Series]:
    """Calculate rolling window-based anomaly scores for local anomaly detection."""
    # Use min_periods=1 to handle edge cases at start of series
    rolling_mean = values.rolling(window=window_size, min_periods=1, center=True).mean()
    rolling_std = values.rolling(window=window_size, min_periods=1, center=True).std()
    
    # Handle zero std case
    rolling_std = rolling_std.replace(0, np.nan)
    
    # Calculate z-score relative to rolling statistics
    anomaly_score = ((values - rolling_mean) / rolling_std).abs()
    anomaly_score = anomaly_score.fillna(0)
    
    is_anomaly = anomaly_score > threshold
    
    return is_anomaly, anomaly_score


# =============================================================================
# MAIN FUNCTIONS
# =============================================================================

def ingest_data(
    data_batches: List[pd.DataFrame],
    validate: bool = True,
    min_quality: Optional[str] = None,
    fill_method: Optional[str] = None,
) -> pd.DataFrame:
    """
    Ingest and consolidate multiple batches of industrial sensor data.
    
    This function must handle real-world data quality issues:
    - Missing or null values
    - Duplicate readings
    - Out-of-order timestamps
    - Data from different sensors with different units
    - Potentially empty batches
    
    Args:
        data_batches: List of DataFrames, each with columns:
            - timestamp (datetime): When the reading was taken
            - sensor (str): Sensor identifier (e.g., "temperature", "pressure")
            - value (float): Sensor reading (may be NaN)
            - unit (str): Unit of measurement
            - quality (str): Data quality flag ("GOOD", "BAD", "UNCERTAIN")
        validate: If True, perform data validation and cleanup
        min_quality: Minimum quality level to keep. Options are:
            - "GOOD": Keep only GOOD quality readings
            - "UNCERTAIN": Keep GOOD and UNCERTAIN readings
            - None (default): Keep all readings regardless of quality
        fill_method: Method to fill missing (NaN) values. Options are:
            - "ffill": Forward fill (use previous valid value)
            - "bfill": Backward fill (use next valid value)
            - "linear": Linear interpolation between valid values
            - None (default): Keep NaN values as is
    
    Returns:
        Consolidated DataFrame with cleaned, deduplicated, and sorted data.
        Should maintain all original columns plus any derived quality metrics.
    
    Raises:
        ValueError: If data_batches is empty or contains invalid data structures
        ValueError: If min_quality is not a valid option
        ValueError: If fill_method is not a valid option
    
    Example:
        >>> batches = simulator.get_batch_readings(num_batches=5)
        >>> clean_data = ingest_data(batches, validate=True)
        >>> print(f"Ingested {len(clean_data)} readings from {len(batches)} batches")
        
        >>> # Get only reliable readings
        >>> good_data = ingest_data(batches, min_quality="GOOD")
        
        >>> # Fill missing values with linear interpolation
        >>> filled_data = ingest_data(batches, fill_method="linear")
    
    CANDIDATE TODO:
    - Implement robust data ingestion
    - Handle edge cases (empty batches, all bad quality, etc.)
    - Remove duplicates intelligently
    - Sort by timestamp
    - Consider filtering by quality flags
    - Document your data cleaning strategy in NOTES.md
    """
    # Input Validation - empty list is an error
    if data_batches is None or len(data_batches) == 0:
        raise ValueError("data_batches cannot be empty or None")
    
    # Validate min_quality parameter
    valid_quality_levels = {"GOOD", "UNCERTAIN", None}
    if min_quality not in valid_quality_levels:
        raise ValueError(
            f"min_quality must be 'GOOD', 'UNCERTAIN', or None. Got: {min_quality}"
        )
    
    # Validate fill_method parameter
    valid_fill_methods = {"ffill", "bfill", "linear", None}
    if fill_method not in valid_fill_methods:
        raise ValueError(
            f"fill_method must be 'ffill', 'bfill', 'linear', or None. Got: {fill_method}"
        )
    
    # Filter out empty DataFrames
    valid_batches = []
    for i, batch in enumerate(data_batches):
        if batch is None:
            continue
        if not isinstance(batch, pd.DataFrame):
            raise ValueError(f"Batch {i} is not a DataFrame")
        if len(batch) == 0:
            continue  # Skip empty batches gracefully (connection dropouts)
        valid_batches.append(batch)
    
    # If all batches were empty/invalid, raise error
    if len(valid_batches) == 0:
        raise ValueError("All batches are empty or invalid")
    
    # Concatenate all valid batches
    consolidated = pd.concat(valid_batches, ignore_index=True)
    
    if validate:
        # Ensure timestamp is datetime type
        if not pd.api.types.is_datetime64_any_dtype(consolidated["timestamp"]):
            consolidated["timestamp"] = pd.to_datetime(consolidated["timestamp"])
        
        # Remove exact duplicates (all columns identical)
        consolidated = consolidated.drop_duplicates()
        
        # For same timestamp + sensor, keep the one with best quality
        # Quality hierarchy: GOOD > UNCERTAIN > BAD
        quality_order = {"GOOD": 0, "UNCERTAIN": 1, "BAD": 2}
        consolidated["_quality_rank"] = consolidated["quality"].map(
            lambda x: quality_order.get(x, 3)
        )
        
        # Sort by quality rank so best quality comes first, then drop duplicates
        consolidated = consolidated.sort_values("_quality_rank")
        consolidated = consolidated.drop_duplicates(
            subset=["timestamp", "sensor"], 
            keep="first"
        )
        consolidated = consolidated.drop(columns=["_quality_rank"])
    
    # Filter by minimum quality level if specified
    if min_quality is not None:
        if min_quality == "GOOD":
            consolidated = consolidated[consolidated["quality"] == "GOOD"]
        elif min_quality == "UNCERTAIN":
            consolidated = consolidated[consolidated["quality"].isin(["GOOD", "UNCERTAIN"])]
        
        # Check if filtering removed all data
        if len(consolidated) == 0:
            raise ValueError(
                f"No readings remain after filtering for min_quality='{min_quality}'"
            )
    
    # Sort by timestamp
    consolidated = consolidated.sort_values(
        by=["timestamp", "sensor"],
        ascending=[True, True]
    ).reset_index(drop=True)
    
    # Fill missing values if requested (applied per sensor to avoid mixing data)
    if fill_method is not None:
        filled_frames = []
        for sensor_name in consolidated["sensor"].unique():
            sensor_data = consolidated[consolidated["sensor"] == sensor_name].copy()
            
            if fill_method == "ffill":
                sensor_data["value"] = sensor_data["value"].ffill()
            elif fill_method == "bfill":
                sensor_data["value"] = sensor_data["value"].bfill()
            elif fill_method == "linear":
                sensor_data["value"] = sensor_data["value"].interpolate(method="linear")
            
            filled_frames.append(sensor_data)
        
        consolidated = pd.concat(filled_frames, ignore_index=True)
        consolidated = consolidated.sort_values(
            by=["timestamp", "sensor"],
            ascending=[True, True]
        ).reset_index(drop=True)
    
    return consolidated


def detect_anomalies(
    data: pd.DataFrame,
    sensor_name: str,
    method: str = "zscore",
    threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Detect anomalies in sensor data using statistical methods.
    
    Industrial sensors can produce anomalous readings due to:
    - Equipment malfunctions
    - Environmental changes
    - Sensor calibration drift
    - Communication errors
    
    Args:
        data: DataFrame from ingest_data() containing sensor readings
        sensor_name: Name of the sensor to analyze (e.g., "temperature")
        method: Detection method - "zscore", "iqr", or "rolling"
            - "zscore": Flag values beyond threshold standard deviations from mean
            - "iqr": Flag values beyond threshold * IQR from quartiles
            - "rolling": Flag based on rolling window statistics
        threshold: Sensitivity parameter (interpretation depends on method)
    
    Returns:
        DataFrame with original data plus new columns:
            - is_anomaly (bool): True if reading is anomalous
            - anomaly_score (float): Numeric score indicating severity
            - detection_method (str): Method used for detection
    
    Raises:
        ValueError: If sensor_name not found or method not supported
        ValueError: If insufficient data for the chosen method
    
    Example:
        >>> anomalies = detect_anomalies(clean_data, "temperature", method="zscore", threshold=3.0)
        >>> num_anomalies = anomalies['is_anomaly'].sum()
        >>> print(f"Found {num_anomalies} anomalies in temperature data")
    
    CANDIDATE TODO:
    - Implement at least the "zscore" method (others are optional but valued)
    - Handle missing values appropriately
    - Consider data quality flags in anomaly detection
    - Return meaningful anomaly scores for ranking/prioritization
    - Think about edge cases: what if all data is anomalous? None is?
    - Document your approach and limitations in NOTES.md
    """
    # Input Validation
    if data is None or not isinstance(data, pd.DataFrame):
        raise ValueError("data must be a valid DataFrame")
    
    if len(data) == 0:
        raise ValueError("data DataFrame is empty")
    
    _validate_dataframe_structure(data, "Input data: ")
    
    # Check if sensor exists
    unique_sensors = data["sensor"].unique()
    if sensor_name not in unique_sensors:
        raise ValueError(
            f"Sensor '{sensor_name}' not found. Available sensors: {list(unique_sensors)}"
        )
    
    # Validate method
    supported_methods = {"zscore", "iqr", "rolling"}
    if method not in supported_methods:
        raise ValueError(
            f"Method '{method}' not supported. Use one of: {supported_methods}"
        )
    
    # Validate threshold
    if threshold < 0:
        raise ValueError(
            f"Threshold must be non-negative, got {threshold}"
        )
    
    # Prepare output DataFrame
    result = data.copy()
    
    # Initialize anomaly columns if they do not exist, otherwise preserve existing values
    # This allows calling detect_anomalies multiple times for different sensors
    if "is_anomaly" not in result.columns:
        result["is_anomaly"] = False
    if "anomaly_score" not in result.columns:
        result["anomaly_score"] = 0.0
    if "detection_method" not in result.columns:
        result["detection_method"] = ""
    
    # Get sensor data
    sensor_mask = result["sensor"] == sensor_name
    sensor_values = result.loc[sensor_mask, "value"].copy()
    
    # Check for sufficient data
    valid_values = sensor_values.dropna()
    if len(valid_values) < 2:
        return result  # Not enough data, return with no anomalies
    
    # Apply detection method
    if method == "zscore":
        anomaly_scores = _calculate_zscore(sensor_values)
        is_anomaly = anomaly_scores > threshold
        anomaly_scores = anomaly_scores.fillna(0)
        is_anomaly = is_anomaly.fillna(False)
        
    elif method == "iqr":
        is_anomaly, anomaly_scores = _calculate_iqr_score(
            sensor_values.fillna(sensor_values.median()),
            threshold
        )
        # Mark NaN original values as not anomalous
        is_anomaly = is_anomaly.where(sensor_values.notna(), False)
        anomaly_scores = anomaly_scores.where(sensor_values.notna(), 0)
        
    elif method == "rolling":
        is_anomaly, anomaly_scores = _calculate_rolling_score(
            sensor_values.ffill().bfill(),
            threshold
        )
        # Mark NaN original values as not anomalous
        is_anomaly = is_anomaly.where(sensor_values.notna(), False)
        anomaly_scores = anomaly_scores.where(sensor_values.notna(), 0)
    
    # Update result DataFrame for this sensor only
    result.loc[sensor_mask, "is_anomaly"] = is_anomaly.values
    result.loc[sensor_mask, "anomaly_score"] = anomaly_scores.values
    result.loc[sensor_mask, "detection_method"] = method
    result["is_anomaly"] = result["is_anomaly"].astype(bool)
    
    return result


def summarize_metrics(
    data: pd.DataFrame,
    group_by: Optional[str] = "sensor",
    time_window: Optional[str] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Generate summary statistics for industrial sensor data.
    
    Summaries help operators and engineers understand system behavior:
    - Overall sensor performance
    - Data quality metrics
    - Temporal patterns
    - Anomaly rates
    
    Args:
        data: DataFrame from ingest_data() or detect_anomalies()
        group_by: Column to group by (typically "sensor")
        time_window: Optional pandas frequency string for time-based aggregation
            Examples: "1h" (hourly), "15min" (15 minutes), "1d" (daily)
            If None, compute overall statistics without time grouping
    
    Returns:
        Nested dictionary structure:
        {
            "sensor_name": {
                "mean": float,
                "std": float,
                "min": float,
                "max": float,
                "count": int,
                "null_count": int,
                "good_quality_pct": float,
                "anomaly_rate": float,  # if anomaly data available
                # ... additional metrics as appropriate
            },
            ...
        }
        
        If time_window is specified, returns time-indexed groups.
    
    Raises:
        ValueError: If group_by column doesn't exist
        ValueError: If data is empty or invalid
    
    Example:
        >>> metrics = summarize_metrics(anomaly_data, group_by="sensor")
        >>> temp_metrics = metrics["temperature"]
        >>> print(f"Temperature: {temp_metrics['mean']:.1f}°C ± {temp_metrics['std']:.1f}")
        >>> print(f"Data quality: {temp_metrics['good_quality_pct']:.1f}% good readings")
    
    CANDIDATE TODO:
    - Compute essential statistics (mean, std, min, max, count)
    - Calculate data quality metrics (null rate, quality flag distribution)
    - If anomaly detection was run, include anomaly statistics
    - Handle time-based grouping if time_window is provided
    - Consider what metrics are most valuable for industrial monitoring
    - Ensure robust handling of edge cases (all nulls, single value, etc.)
    - Document your metric choices in NOTES.md
    """
    # Input Validation
    if data is None or not isinstance(data, pd.DataFrame):
        raise ValueError("data must be a valid DataFrame")
    
    if len(data) == 0:
        raise ValueError("data DataFrame is empty")
    
    # Validate group_by column exists
    if group_by is not None and group_by not in data.columns:
        raise ValueError(
            f"group_by column '{group_by}' not found. Available columns: {list(data.columns)}"
        )
    
    def compute_group_metrics(group_df: pd.DataFrame) -> Dict[str, float]:
        """Compute all metrics for a single group."""
        values = group_df["value"]
        
        metrics = {
            # Core statistics
            "mean": float(values.mean()) if not values.isna().all() else float('nan'),
            "std": float(values.std()) if len(values.dropna()) > 1 else 0.0,
            "min": float(values.min()) if not values.isna().all() else float('nan'),
            "max": float(values.max()) if not values.isna().all() else float('nan'),
            "count": int(len(values)),
            
            # Data quality metrics
            "null_count": int(values.isna().sum()),
            "null_rate": float(values.isna().mean()) * 100,
        }
        
        # Quality flag distribution
        if "quality" in group_df.columns:
            quality_counts = group_df["quality"].value_counts()
            total = len(group_df)
            
            good_count = quality_counts.get("GOOD", 0)
            bad_count = quality_counts.get("BAD", 0)
            uncertain_count = quality_counts.get("UNCERTAIN", 0)
            
            metrics["good_quality_pct"] = float(good_count / total * 100) if total > 0 else 0.0
            metrics["bad_quality_pct"] = float(bad_count / total * 100) if total > 0 else 0.0
            metrics["uncertain_quality_pct"] = float(uncertain_count / total * 100) if total > 0 else 0.0
        else:
            metrics["good_quality_pct"] = 100.0
        
        # Anomaly metrics (if anomaly detection was run)
        if "is_anomaly" in group_df.columns:
            anomaly_count = group_df["is_anomaly"].sum()
            total_readings = len(group_df)
            metrics["anomaly_count"] = int(anomaly_count)
            metrics["anomaly_rate"] = float(anomaly_count / total_readings * 100) if total_readings > 0 else 0.0
            
            if "anomaly_score" in group_df.columns and anomaly_count > 0:
                anomalous_scores = group_df.loc[group_df["is_anomaly"], "anomaly_score"]
                metrics["avg_anomaly_score"] = float(anomalous_scores.mean())
            else:
                metrics["avg_anomaly_score"] = 0.0
        
        # Additional useful metrics
        valid_values = values.dropna()
        if len(valid_values) > 0:
            metrics["median"] = float(valid_values.median())
            metrics["range"] = float(metrics["max"] - metrics["min"]) if not (pd.isna(metrics["max"]) or pd.isna(metrics["min"])) else 0.0
            
            # Coefficient of variation
            if metrics["mean"] != 0 and not pd.isna(metrics["mean"]):
                metrics["cv"] = float(metrics["std"] / abs(metrics["mean"]) * 100)
            else:
                metrics["cv"] = 0.0
        else:
            metrics["median"] = float('nan')
            metrics["range"] = 0.0
            metrics["cv"] = 0.0
        
        return metrics
    
    result: Dict[str, Dict[str, float]] = {}
    
    if time_window is not None:
        # Time-based grouping
        if "timestamp" not in data.columns:
            raise ValueError("timestamp column required for time-based grouping")
        
        data = data.copy()
        if not pd.api.types.is_datetime64_any_dtype(data["timestamp"]):
            data["timestamp"] = pd.to_datetime(data["timestamp"])
        
        data = data.set_index("timestamp")
        
        if group_by is not None:
            for group_name in data[group_by].unique():
                group_data = data[data[group_by] == group_name]
                for time_key, time_group in group_data.resample(time_window):
                    if len(time_group) > 0:
                        key = f"{group_name}_{time_key}"
                        result[key] = compute_group_metrics(time_group.reset_index())
        else:
            for time_key, time_group in data.resample(time_window):
                if len(time_group) > 0:
                    key = str(time_key)
                    result[key] = compute_group_metrics(time_group.reset_index())
    else:
        # No time-based grouping
        if group_by is not None:
            for group_name, group_data in data.groupby(group_by):
                result[str(group_name)] = compute_group_metrics(group_data)
        else:
            result["all"] = compute_group_metrics(data)
    
    return result


def detect_correlated_anomalies(
    data: pd.DataFrame,
    time_tolerance: str = "1s",
    min_sensors: int = 2,
) -> pd.DataFrame:
    """
    Detect when multiple sensors have anomalies at the same time.
    
    In industrial settings, correlated anomalies often indicate equipment failures.
    For example, if temperature and pressure both spike together, that is more
    serious than just one sensor acting up.
    
    Args:
        data: DataFrame from detect_anomalies() containing is_anomaly column
        time_tolerance: How close in time anomalies must be to count as correlated.
            Uses pandas frequency strings like "1s" (1 second), "5s", "1min".
        min_sensors: Minimum number of sensors that must be anomalous together
            to count as a correlated event. Default is 2.
    
    Returns:
        DataFrame with correlated anomaly events, containing:
            - timestamp: When the correlated anomaly occurred
            - sensors: List of sensors that were anomalous together
            - sensor_count: How many sensors were involved
            - avg_anomaly_score: Average anomaly score across the sensors
    
    Raises:
        ValueError: If data is missing required columns
        ValueError: If min_sensors is less than 2
    
    Example:
        >>> anomaly_data = detect_anomalies(clean_data, "temperature", method="zscore")
        >>> anomaly_data = detect_anomalies(anomaly_data, "pressure", method="zscore")
        >>> correlated = detect_correlated_anomalies(anomaly_data, time_tolerance="5s")
        >>> print(f"Found {len(correlated)} correlated anomaly events")
    """
    # Input validation
    if data is None or not isinstance(data, pd.DataFrame):
        raise ValueError("data must be a valid DataFrame")
    
    if len(data) == 0:
        raise ValueError("data DataFrame is empty")
    
    if "is_anomaly" not in data.columns:
        raise ValueError(
            "data must contain 'is_anomaly' column. Run detect_anomalies() first."
        )
    
    if "timestamp" not in data.columns:
        raise ValueError("data must contain 'timestamp' column")
    
    if "sensor" not in data.columns:
        raise ValueError("data must contain 'sensor' column")
    
    if min_sensors < 2:
        raise ValueError("min_sensors must be at least 2")
    
    # Get only anomalous readings
    anomalies = data[data["is_anomaly"] == True].copy()
    
    if len(anomalies) == 0:
        # No anomalies found, return empty DataFrame with correct structure
        return pd.DataFrame(columns=["timestamp", "sensors", "sensor_count", "avg_anomaly_score"])
    
    # Ensure timestamp is datetime
    if not pd.api.types.is_datetime64_any_dtype(anomalies["timestamp"]):
        anomalies["timestamp"] = pd.to_datetime(anomalies["timestamp"])
    
    # Round timestamps to the specified tolerance for grouping
    anomalies["time_bucket"] = anomalies["timestamp"].dt.floor(time_tolerance)
    
    # Group by time bucket and find events with multiple sensors
    correlated_events = []
    
    for time_bucket, group in anomalies.groupby("time_bucket"):
        unique_sensors = group["sensor"].unique()
        
        if len(unique_sensors) >= min_sensors:
            # This is a correlated anomaly event
            avg_score = 0.0
            if "anomaly_score" in group.columns:
                avg_score = float(group["anomaly_score"].mean())
            
            correlated_events.append({
                "timestamp": time_bucket,
                "sensors": list(unique_sensors),
                "sensor_count": len(unique_sensors),
                "avg_anomaly_score": avg_score,
            })
    
    # Create result DataFrame
    if len(correlated_events) == 0:
        return pd.DataFrame(columns=["timestamp", "sensors", "sensor_count", "avg_anomaly_score"])
    
    result = pd.DataFrame(correlated_events)
    result = result.sort_values("timestamp").reset_index(drop=True)
    
    return result
