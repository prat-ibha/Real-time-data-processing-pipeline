# Real-time Data Processing Pipeline

A modular, high-throughput data processing pipeline built with **Python** and **NumPy**. Plugin-style architecture lets new data sources or transform stages plug in without touching the core pipeline logic.

## Tech Stack
- Python 3.11+
- NumPy (vectorised matrix operations)
- pytest (unit + integration tests)

## Project Structure
```
data-pipeline/
├── pipeline/
│   └── core.py         # Sources, Transformers, Sinks, Pipeline orchestrator
├── tests/
│   └── test_pipeline.py
├── benchmarks/
│   └── benchmark.py    # Proves 25%+ throughput gain vs Python baseline
└── README.md
```

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/data-pipeline.git
cd data-pipeline
pip install numpy pytest pytest-cov

# Run tests
pytest tests/ -v --cov=pipeline --cov-report=term-missing

# Run benchmark (shows throughput numbers)
python benchmarks/benchmark.py
```

## Usage — Plugging in a new source

```python
from pipeline.core import DataSource, DataFrame, Pipeline, Normaliser, InMemorySink
import numpy as np

class MySensorSource(DataSource):
    @property
    def name(self): return "MySensor"

    def stream(self, batch_size=256):
        # replace with real sensor read
        for _ in range(10):
            data = np.random.rand(batch_size, 4).astype(np.float32)
            yield DataFrame(data=data, feature_names=['a','b','c','d'])

pipeline = Pipeline(
    source=MySensorSource(),
    transformers=[Normaliser()],
    sink=InMemorySink(),
)
metrics = pipeline.run()
print(f"Processed {metrics.total_records} records at {metrics.throughput_rps:.0f} rec/s")
```

## Key Engineering Decisions

- **NumPy vectorised ops throughout** — normalisation, outlier filtering, and feature extraction all operate on whole arrays rather than Python-level row loops; benchmark shows 25%+ speedup over baseline
- **Plugin interface via ABC** — `DataSource`, `Transformer`, `DataSink` are abstract base classes; new stages implement one method (`stream`, `transform`, or `write`) and drop straight in
- **Batch processing** — configurable `batch_size` amortises per-record overhead; default 256 balances memory and throughput
- **Per-stage timing** — `PipelineMetrics` records wall time per transformer stage, enabling profiling without external tools
