# Crypto-FX Anomaly Detection System

## Overview
Production-ready anomaly detection for BTC, ETH, and EURUSD using four coordinated techniques:
- Isolation Forest (main model)
- Rolling MAD (baseline)
- Bollinger Z-score (benchmark)
- CUSUM (regime detection)

## Features
- Multi-asset support (crypto + forex)
- Four anomaly detection algorithms
- Composite score fusion
- Anomaly classification (volatility spike, volume anomaly, micro-structure)
- Rich visualization suite

## Installation

```bash
pip install -r requirements.txt
```

## Configuration
Edit configuration files in `config/`:
- `params.yaml` - Detection parameters
- `symbols.yaml` - Asset symbols
- `thresholds.yaml` - Anomaly thresholds

## Usage

Run complete pipeline:
```bash
python src/pipeline/run_all.py
```

Run individual components:
```bash
# Fetch data
python src/data/fetch_data.py

# Build features
python src/features/build_features.py

# Run detectors
python src/detectors/isolation_forest.py
```

## Output Structure
- `data/processed/` - Cleaned data
- `data/features/` - Feature sets
- `reports/anomalies/` - Detection results
- `reports/plots/` - Visualizations

## Testing
```bash
pytest tests/
```

## Project Structure
```
crypto-fx-anomaly-detection/
├── config/          # Configuration files
├── data/            # Data storage
├── src/             # Source code
│   ├── data/        # Data fetching & preprocessing
│   ├── features/    # Feature engineering
│   ├── detectors/   # Anomaly detectors
│   ├── classification/ # Anomaly classification
│   ├── visualization/  # Plotting
│   ├── pipeline/    # Pipeline orchestration
│   └── utils/       # Utilities
└── tests/           # Unit tests

