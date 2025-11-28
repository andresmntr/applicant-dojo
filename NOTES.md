# Implementation Notes

**Candidate Name:** Andrés Montero  
**Date:** November 28, 2025  
**Time Spent:** ~1.75 hours

---

## 📝 Summary

I built a data processing pipeline with three main functions that work together to clean, analyze, and summarize industrial sensor data.

The first function, `ingest_data()`, takes multiple batches of sensor readings and combines them into one clean dataset. It removes duplicates, sorts everything by time, and keeps the best quality reading when there are conflicts.

The second function, `detect_anomalies()`, looks for unusual values in the sensor data. I implemented three different methods: z-score (the required one), IQR, and rolling window. Each one catches different types of problems.

The third function, `summarize_metrics()`, calculates statistics like averages, counts, and quality percentages. It also includes anomaly rates if you ran the detection first.

I focused on making the code reliable and able to handle messy real world data rather than just passing the basic tests.

Beyond the core requirements, I also added two bonus features: a `min_quality` parameter for filtering readings by quality level, and a `detect_correlated_anomalies()` function that finds when multiple sensors spike together.

---

## ✅ Completed

- [x] `ingest_data()` basic functionality
- [x] `ingest_data()` deduplication with quality awareness
- [x] `ingest_data()` sorting by timestamp
- [x] `ingest_data()` input validation
- [x] `detect_anomalies()` z-score method
- [x] `detect_anomalies()` IQR method (bonus)
- [x] `detect_anomalies()` rolling window method (bonus)
- [x] `summarize_metrics()` basic statistics (mean, std, min, max, count)
- [x] `summarize_metrics()` quality metrics (null_count, good_quality_pct)
- [x] `summarize_metrics()` anomaly metrics (anomaly_rate, anomaly_count)
- [x] `summarize_metrics()` time windowing support

---

## 🤔 Assumptions & Design Decisions

### Data Ingestion

**Assumption 1:** I identify duplicates by looking at the timestamp and sensor name together. If two readings have the same timestamp and come from the same sensor, I consider them duplicates.

Why I chose this: In a real factory, a sensor should only produce one reading at any given moment. If we see two readings at the exact same time, something went wrong and we need to pick one.

I also considered checking if the value itself was the same, but that seemed risky because it could keep noisy readings that happened to have different values.

**Assumption 2:** When there are duplicates, I keep the reading with the best quality flag. GOOD beats UNCERTAIN, and UNCERTAIN beats BAD.

Why I chose this: The quality flags exist for a reason. If the system marked one reading as GOOD and another as BAD, we should trust the GOOD one.

**Assumption 3:** Empty batches get skipped quietly, but if you pass an empty list with no batches at all, the function raises an error.

Why I chose this: The simulator documentation says connection dropouts happen around 7% of the time. So getting an empty batch is normal and expected. But if someone passes an empty list, that is probably a bug in their code and they should know about it.

**Assumption 4:** I do not filter out BAD quality readings during ingestion. They stay in the dataset.

Why I chose this: Other parts of the pipeline might want to analyze quality patterns, like "how often do we get bad readings?" If I removed them early, that analysis would be impossible. The caller can always filter them out later if needed.

### Anomaly Detection

**Method choices:** I implemented all three methods because they each catch different problems.

Z-score is good for data that follows a normal distribution. It flags values that are far from the average. The default threshold of 3.0 means we flag anything more than 3 standard deviations away, which should catch about 0.3% of readings if the data is normal.

IQR (Interquartile Range) is more resistant to existing outliers. Unlike z-score, extreme values do not affect the calculation much because it uses quartiles instead of the mean.

Rolling window compares each reading to its neighbors in time. This catches sudden changes that might look normal when you look at all the data together. For example, if temperature is usually 65°C but suddenly jumps to 80°C, that is suspicious even if 80°C appeared before in the historical data.

**Missing values:** I decided that NaN values should not be flagged as anomalies. Missing data is a data quality problem, not a sensor anomaly. I track null counts separately in the metrics.

**Zero variance case:** If all the sensor values are identical, the standard deviation is zero. Dividing by zero would crash the program. Instead, I return an anomaly score of 0 for everything because if all values are the same, none of them are unusual.

**Threshold validation:** I added a check that the threshold cannot be negative. A negative threshold does not make sense and would cause weird behavior.

### Metrics Summarization

**Which metrics I included:** I picked metrics that would be useful for monitoring industrial equipment. The basics like mean, standard deviation, min, max, and count. Quality metrics showing what percentage of readings were good, bad, or uncertain. If anomaly detection was run, I also include the anomaly count and rate.

I added Coefficient of Variation (CV) as a bonus because it lets you compare variability across sensors that have different scales. You cannot directly compare the standard deviation of a temperature sensor to a pressure sensor, but CV normalizes for that.

**Empty data handling:** If a group has no data, I return NaN for the statistics instead of crashing. It is better to see "no data available" in the output than to have the whole pipeline fail.

**Type safety:** I convert all numbers to regular Python types (float, int) instead of leaving them as NumPy types. This prevents problems when you try to export the results to JSON.

---

## ⚠️ Known Limitations

### Edge Cases I Handled

1. All NaN values for a sensor: Returns NaN for statistics but count is still accurate
2. Single data point: Standard deviation returns 0 since you cannot calculate it from one value
3. Zero variance: Z-score returns 0 for all readings instead of crashing
4. Empty batches mixed with valid ones: Empty batches get skipped quietly
5. Negative threshold: Raises an error with a clear message

### Things That Could Be Better

**Large datasets:** Right now everything loads into memory at once. For very large datasets this could run out of memory. A production version should process data in chunks.

**Time zones:** I assume all timestamps are in the same timezone. If someone mixes timestamps from different timezones, the sorting could be wrong.

**Unit consistency:** I do not check if the units are consistent for each sensor. If someone accidentally mixes Celsius and Fahrenheit readings for the same sensor, the averages would be meaningless.

### Performance Notes

Memory usage could be high because `pd.concat()` creates a full copy of the data. For batch lists with millions of readings, this might be a problem.

The deduplication step sorts the data which takes O(n log n) time. This is fine for typical industrial data volumes.

---

## 🚀 Next Steps

If I had more time, here is what I would improve or add:

### Priority 1: Configurable Quality Filtering

- [x] **What:** Add a parameter to `ingest_data()` like `min_quality="GOOD"` so users can filter out BAD or UNCERTAIN readings during ingestion.
- **Why:** Operators often want only reliable data for their analysis. Right now they would have to filter manually after ingestion.

### Priority 2: Sensor Correlation Analysis

- [x] **What:** Add a function that detects when multiple sensors spike together at the same time.
- **Why:** In industrial settings, correlated anomalies often indicate equipment failures. Temperature and pressure both going abnormal together is more serious than just one sensor acting up.

### Priority 3: Data Interpolation for Missing Values

- [x] **What:** Add an option to fill NaN values using interpolation (linear, forward fill, etc.) instead of leaving them empty.
- **Why:** Some downstream analysis requires complete data without gaps. Giving users interpolation options saves them from doing it manually.

### Priority 4: Additional Edge Case Tests

- [x] **What:** Write more tests beyond the exposed ones to prove robustness.
- **Why:** The hidden tests probably check things like extremely large datasets, all sensors with identical values, or edge cases I have not thought of. More tests would help catch problems early.

**Tests added in `tests/test_extensions.py`:**

- 6 tests for `fill_method` parameter (ffill, bfill, linear, per-sensor isolation)
- 5 tests for `min_quality` parameter (valid inputs, invalid inputs, edge cases)
- 6 tests for `detect_correlated_anomalies()` (finding events, time tolerance, validation)

---

### Future Improvements (if more time available)

- [ ] **Sensor Health Score.** Combine quality metrics and anomaly rates into a single 0-100 score per sensor. Useful for dashboards where operators need a quick overview.

- [ ] **Streaming Processing.** Process data in chunks for datasets too large to fit in memory. Important for production systems with millions of readings.

- [ ] **Custom Alert Thresholds.** Let users define different anomaly thresholds per sensor type. Temperature might need tighter bounds than pressure.

- [ ] **Unit Validation.** Check that units are consistent for each sensor. Catch cases where someone accidentally mixes Celsius and Fahrenheit.

---

## ❓ Questions for the Team

1. **Data volume:** How much data do you typically process? Knowing the volume would help me decide if streaming or chunked processing is needed.

2. **Duplicate handling:** I chose to keep the GOOD quality reading when there are duplicates. Is this the right business rule or do you handle it differently?

3. **Anomaly tracking:** Should the system track anomalies over time? For example, "this sensor has been abnormal for 5 minutes" versus just flagging individual readings.

4. **Real time needs:** Is this for batch processing historical data, or does it need to work in real time?

5. **Other patterns:** I implemented correlated anomaly detection. What other multi-sensor patterns would be valuable to detect in your production systems?

---

## 💡 Interesting Challenges

**Most challenging part:** Figuring out the best way to handle duplicates when quality flags differ. I tried a few approaches before settling on sorting by quality rank first, then dropping duplicates. This pattern is both clear to read and efficient.

**Most interesting part:** The rolling window anomaly detection. It is conceptually different from the other methods because it looks at local patterns instead of global statistics. A value can be normal historically but still be an anomaly if it represents a sudden change.

**Something I learned:** The pandas `fillna(method='ffill')` syntax is deprecated in newer versions. You need to use `ffill()` directly now.

---

## 🔧 Development Environment

- **Python version:** 3.13.2
- **OS:** macOS
- **Editor/IDE:** Cursor
- **Libraries:** pandas 2.3.3, numpy 2.3.5, pytest for testing

---

## 📚 References

- [Pandas drop_duplicates documentation](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.drop_duplicates.html)
- [Z-Score on Wikipedia](https://en.wikipedia.org/wiki/Standard_score)
- [IQR Method on Wikipedia](https://en.wikipedia.org/wiki/Interquartile_range)

---

## 💭 Final Thoughts

I tried to build something that would actually work in production, not just pass the tests. The main ideas I followed:

1. Fail early with clear error messages so problems are easy to debug
2. Handle unexpected situations like empty data or zero variance gracefully
3. When in doubt, be conservative and do not flag something as an anomaly
4. Document my assumptions because other people will need to understand the code

The code is organized with helper functions separated from the main logic. I added comments where the reasoning might not be obvious.

---

**Thank you for the opportunity!** I look forward to discussing this implementation.
