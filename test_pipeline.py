"""
Tests for data processing pipeline.
Run: pytest tests/ -v --cov=pipeline
"""
import pytest
import numpy as np
from pipeline.core import (
    DataFrame, SyntheticSensor, Normaliser, OutlierFilter,
    FeatureExtractor, RollingStats, InMemorySink, Pipeline
)


@pytest.fixture
def sample_frame():
    data = np.array([
        [25.0, 101.3, 0.5, 300.0, 0.0],
        [26.0, 102.0, 0.3, 400.0, 1.0],
        [24.5, 100.8, 0.8, 250.0, 2.0],
        [27.0, 103.1, 0.2, 500.0, 3.0],
        [23.0,  99.5, 1.2, 150.0, 4.0],
    ], dtype=np.float32)
    return DataFrame(data=data, feature_names=['temperature', 'pressure', 'vibration', 'light', 'timestamp'])


class TestDataFrame:
    def test_shape_properties(self, sample_frame):
        assert sample_frame.n_samples == 5
        assert sample_frame.n_features == 5

    def test_get_feature(self, sample_frame):
        temp = sample_frame.get_feature('temperature')
        assert temp.shape == (5,)
        assert pytest.approx(temp[0], abs=0.01) == 25.0


class TestSyntheticSensor:
    def test_yields_correct_record_count(self):
        source = SyntheticSensor(n_records=1000)
        total = sum(f.n_samples for f in source.stream(batch_size=100))
        assert total == 1000

    def test_feature_names(self):
        source = SyntheticSensor(n_records=100)
        frame = next(source.stream(batch_size=100))
        assert 'temperature' in frame.feature_names
        assert 'pressure' in frame.feature_names

    def test_batch_size_respected(self):
        source = SyntheticSensor(n_records=500)
        for frame in source.stream(batch_size=64):
            assert frame.n_samples <= 64


class TestNormaliser:
    def test_output_shape_unchanged(self, sample_frame):
        result = Normaliser().transform(sample_frame)
        assert result.data.shape == sample_frame.data.shape

    def test_mean_near_zero(self, sample_frame):
        result = Normaliser().transform(sample_frame)
        means = result.data.mean(axis=0)
        np.testing.assert_allclose(means, 0.0, atol=1e-5)

    def test_std_near_one(self, sample_frame):
        result = Normaliser().transform(sample_frame)
        stds = result.data.std(axis=0)
        np.testing.assert_allclose(stds, 1.0, atol=1e-4)

    def test_metadata_flag(self, sample_frame):
        result = Normaliser().transform(sample_frame)
        assert result.metadata.get('normalised') is True


class TestOutlierFilter:
    def test_removes_extreme_outliers(self):
        data = np.array([[1.0], [2.0], [1.5], [100.0], [1.8]], dtype=np.float32)
        frame = DataFrame(data=data, feature_names=['x'])
        result = OutlierFilter(n_sigma=2.0).transform(frame)
        assert result.n_samples < frame.n_samples

    def test_passes_clean_data(self, sample_frame):
        result = OutlierFilter(n_sigma=3.0).transform(sample_frame)
        assert result.n_samples == sample_frame.n_samples

    def test_metadata_records_removed_count(self):
        data = np.array([[1.0], [1.0], [1.0], [999.0]], dtype=np.float32)
        frame = DataFrame(data=data, feature_names=['x'])
        result = OutlierFilter(n_sigma=1.5).transform(frame)
        assert 'outliers_removed' in result.metadata


class TestFeatureExtractor:
    def test_adds_derived_features(self, sample_frame):
        result = FeatureExtractor().transform(sample_frame)
        assert result.n_features > sample_frame.n_features

    def test_output_feature_names_extended(self, sample_frame):
        result = FeatureExtractor().transform(sample_frame)
        assert 'temp_x_pressure' in result.feature_names
        assert 'vibration_sq' in result.feature_names

    def test_custom_extractor_plugin(self, sample_frame):
        custom = [('temp_doubled', lambda d, _: d[:, 0] * 2)]
        result = FeatureExtractor(extractors=custom).transform(sample_frame)
        assert 'temp_doubled' in result.feature_names


class TestRollingStats:
    def test_doubles_feature_count_plus_original(self, sample_frame):
        result = RollingStats(window=3).transform(sample_frame)
        # original + 2x original (mean + std)
        assert result.n_features == sample_frame.n_features * 3

    def test_output_row_count_unchanged(self, sample_frame):
        result = RollingStats(window=3).transform(sample_frame)
        assert result.n_samples == sample_frame.n_samples


class TestPipeline:
    def test_full_pipeline_runs(self):
        source = SyntheticSensor(n_records=500)
        transforms = [Normaliser(), OutlierFilter(), FeatureExtractor()]
        sink = InMemorySink()
        pipeline = Pipeline(source, transforms, sink, batch_size=128)
        metrics = pipeline.run()
        assert metrics.total_records == 500

    def test_sink_receives_data(self):
        source = SyntheticSensor(n_records=200)
        sink = InMemorySink()
        pipeline = Pipeline(source, [Normaliser()], sink, batch_size=100)
        pipeline.run()
        assert len(sink.frames) > 0
        result = sink.to_numpy()
        assert result.shape[0] == 200

    def test_throughput_metric_populated(self):
        source = SyntheticSensor(n_records=1000)
        sink = InMemorySink()
        metrics = Pipeline(source, [Normaliser()], sink, batch_size=256).run()
        assert metrics.throughput_rps > 0

    def test_empty_transformer_list(self):
        source = SyntheticSensor(n_records=100)
        sink = InMemorySink()
        Pipeline(source, [], sink).run()
        assert sink.to_numpy().shape[0] == 100
