# Complete Crypto-FX Anomaly Detection System

## Project Overview

A production-ready multi-asset anomaly detection system for cryptocurrency (BTC, ETH) and forex (EURUSD) markets using four coordinated detection techniques:
- **Isolation Forest** (main ML model)
- **Rolling MAD** (baseline, real-time friendly)
- **Bollinger Z-score** (classical benchmark)
- **CUSUM** (regime-shift & shock detection)

---

## 📁 FILE: README.md

```markdown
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
```
```

---

## 📁 FILE: requirements.txt

```
# Core dependencies
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
pyyaml>=6.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0

# Data fetching (optional, can use CSV)
yfinance>=0.2.0
ccxt>=4.0.0

# Testing
pytest>=7.4.0
pytest-cov>=4.1.0

# Utilities
python-dateutil>=2.8.2
```

---

## 📁 FILE: config/params.yaml

**Purpose**: Central parameter store for all detection algorithms and pipeline settings.

**Usage**: Loaded by all modules to ensure consistent parameters across the system.

```yaml
# Global parameters
project_name: "crypto-fx-anomaly-detection"
random_state: 42
n_jobs: -1

# Data parameters
data:
  lookback_days: 365
  frequency: "1h"  # 1-hour candles
  validation_split: 0.2

# Feature engineering
features:
  return_periods: [1, 4, 12, 24]  # hours
  volatility_window: 24  # hours
  volume_window: 24
  mad_window: 24

# Isolation Forest parameters
isolation_forest:
  n_estimators: 100
  max_samples: 256
  contamination: 0.05
  max_features: 1.0
  bootstrap: false

# Rolling MAD parameters
rolling_mad:
  window: 24
  threshold_multiplier: 3.0
  min_periods: 12

# Bollinger parameters
bollinger:
  window: 20
  num_std: 2.0
  zscore_threshold: 2.5

# CUSUM parameters
cusum:
  threshold: 3.0
  drift: 0.5
  reset_on_detection: true

# Score fusion
fusion:
  weights:
    isolation_forest: 0.40
    rolling_mad: 0.25
    bollinger: 0.20
    cusum: 0.15
  composite_threshold: 0.65

# Classification thresholds
classification:
  volatility_spike_threshold: 0.03  # 3% price change
  volume_spike_threshold: 2.0  # 2x average volume
  microstructure_threshold: 0.7  # composite score threshold

# Visualization
visualization:
  figsize: [16, 10]
  dpi: 100
  style: "seaborn-v0_8-darkgrid"
```

---

## 📁 FILE: config/symbols.yaml

**Purpose**: Define all assets to analyze with their metadata.

```yaml
symbols:
  - symbol: "BTC"
    name: "Bitcoin"
    type: "crypto"
    base_currency: "USD"
    data_source: "yfinance"
    ticker: "BTC-USD"
    
  - symbol: "ETH"
    name: "Ethereum"
    type: "crypto"
    base_currency: "USD"
    data_source: "yfinance"
    ticker: "ETH-USD"
    
  - symbol: "EURUSD"
    name: "Euro/US Dollar"
    type: "forex"
    base_currency: "USD"
    data_source: "yfinance"
    ticker: "EURUSD=X"
```

---

## 📁 FILE: config/thresholds.yaml

**Purpose**: Define anomaly classification thresholds per asset type.

```yaml
# Asset-specific thresholds
thresholds:
  crypto:
    volatility_high: 0.05  # 5% hourly return
    volatility_medium: 0.03
    volume_multiplier: 3.0
    
  forex:
    volatility_high: 0.02  # 2% hourly return
    volatility_medium: 0.01
    volume_multiplier: 2.5
    
# Global anomaly score thresholds
anomaly_levels:
  critical: 0.85
  high: 0.70
  medium: 0.55
  low: 0.40
```

---

## 📁 FILE: src/utils/logger.py

**Purpose**: Centralized logging configuration.

**Outputs**: Configured logger instance for consistent logging across modules.

```python
import logging
import sys
from pathlib import Path

def setup_logger(name: str, log_file: str = None, level=logging.INFO):
    """
    Setup logger with console and optional file output.
    
    Args:
        name: Logger name
        log_file: Optional log file path
        level: Logging level
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

# Default logger
logger = setup_logger('anomaly_detection', 'logs/pipeline.log')
```

---

## 📁 FILE: src/utils/scaling.py

**Purpose**: Consistent data scaling utilities for all detectors.

**Assumptions**: All detectors use StandardScaler for feature normalization.

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple

class RobustScaler:
    """Robust scaling using median and IQR"""
    
    def __init__(self):
        self.median_ = None
        self.iqr_ = None
        
    def fit(self, X: np.ndarray) -> 'RobustScaler':
        """Fit scaler to data"""
        self.median_ = np.median(X, axis=0)
        q75 = np.percentile(X, 75, axis=0)
        q25 = np.percentile(X, 25, axis=0)
        self.iqr_ = q75 - q25
        return self
        
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform data"""
        return (X - self.median_) / (self.iqr_ + 1e-8)
        
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform"""
        self.fit(X)
        return self.transform(X)

def scale_features(df: pd.DataFrame, method: str = 'standard') -> Tuple[pd.DataFrame, object]:
    """
    Scale features for anomaly detection.
    
    Args:
        df: DataFrame with features
        method: 'standard' or 'robust'
        
    Returns:
        Scaled DataFrame and fitted scaler
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'robust':
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    
    scaled_data = scaler.fit_transform(df.values)
    scaled_df = pd.DataFrame(
        scaled_data,
        index=df.index,
        columns=df.columns
    )
    
    return scaled_df, scaler
```

---

## 📁 FILE: src/utils/time_utils.py

**Purpose**: Time handling utilities for consistent datetime operations.

```python
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

def get_lookback_date(days: int) -> datetime:
    """Get date N days ago"""
    return datetime.now() - timedelta(days=days)

def resample_ohlcv(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Resample OHLCV data to different frequency.
    
    Args:
        df: DataFrame with OHLCV columns
        freq: Pandas frequency string (e.g., '1h', '1d')
        
    Returns:
        Resampled DataFrame
    """
    resampled = df.resample(freq).agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    })
    return resampled.dropna()

def ensure_datetime_index(df: pd.DataFrame, date_column: Optional[str] = None) -> pd.DataFrame:
    """Ensure DataFrame has datetime index"""
    if date_column:
        df = df.copy()
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.set_index(date_column)
    
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    
    return df
```

---

## 📁 FILE: src/pipeline/config_reader.py

**Purpose**: Load and validate configuration files.

**Outputs**: Configuration dictionaries for use across the system.

```python
import yaml
from pathlib import Path
from typing import Dict, Any
from src.utils.logger import logger

class ConfigReader:
    """Read and validate configuration files"""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        
    def load_yaml(self, filename: str) -> Dict[str, Any]:
        """Load YAML configuration file"""
        filepath = self.config_dir / filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"Config file not found: {filepath}")
        
        with open(filepath, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Loaded config: {filename}")
        return config
    
    def load_all(self) -> Dict[str, Any]:
        """Load all configuration files"""
        return {
            'params': self.load_yaml('params.yaml'),
            'symbols': self.load_yaml('symbols.yaml'),
            'thresholds': self.load_yaml('thresholds.yaml')
        }
    
    def get_param(self, config: Dict, *keys, default=None) -> Any:
        """Safely navigate nested config dictionary"""
        result = config
        for key in keys:
            if isinstance(result, dict):
                result = result.get(key, default)
            else:
                return default
        return result

# Global config reader instance
config_reader = ConfigReader()
```

---

## 📁 FILE: src/data/fetch_data.py

**Purpose**: Fetch raw market data for all symbols from various sources.

**Outputs**: Raw OHLCV data saved to `data/raw/{symbol}.csv`

**Assumptions**: 
- Uses yfinance for data fetching
- Fetches hourly data by default
- Lookback period from params.yaml

```python
import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List
from src.pipeline.config_reader import config_reader
from src.utils.logger import logger
from src.utils.time_utils import get_lookback_date

class DataFetcher:
    """Fetch market data for multiple symbols"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.params = config['params']
        self.symbols = config['symbols']['symbols']
        self.output_dir = Path("data/raw")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def fetch_symbol(self, symbol_config: Dict) -> pd.DataFrame:
        """
        Fetch data for a single symbol.
        
        Args:
            symbol_config: Symbol configuration from symbols.yaml
            
        Returns:
            DataFrame with OHLCV data
        """
        symbol = symbol_config['symbol']
        ticker = symbol_config['ticker']
        
        logger.info(f"Fetching data for {symbol} ({ticker})")
        
        # Calculate date range
        lookback = self.params['data']['lookback_days']
        end_date = datetime.now()
        start_date = get_lookback_date(lookback)
        
        try:
            # Fetch data
            data = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                interval='1h',
                progress=False
            )
            
            if data.empty:
                logger.warning(f"No data fetched for {symbol}")
                return pd.DataFrame()
            
            # Standardize column names
            data.columns = data.columns.str.lower()
            
            # Add metadata
            data['symbol'] = symbol
            data['asset_type'] = symbol_config['type']
            
            logger.info(f"Fetched {len(data)} records for {symbol}")
            return data
            
        except Exception as e:
            logger.error(f"Error fetching {symbol}: {e}")
            return pd.DataFrame()
    
    def fetch_all(self) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for all configured symbols.
        
        Returns:
            Dictionary mapping symbol to DataFrame
        """
        results = {}
        
        for symbol_config in self.symbols:
            symbol = symbol_config['symbol']
            df = self.fetch_symbol(symbol_config)
            
            if not df.empty:
                # Save raw data
                output_path = self.output_dir / f"{symbol}.csv"
                df.to_csv(output_path)
                logger.info(f"Saved raw data: {output_path}")
                results[symbol] = df
        
        return results

def main():
    """Main execution"""
    config = config_reader.load_all()
    fetcher = DataFetcher(config)
    fetcher.fetch_all()
    logger.info("Data fetching complete")

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/data/preprocess.py

**Purpose**: Clean and preprocess raw data with consistent quality checks.

**Inputs**: Raw CSV files from `data/raw/`

**Outputs**: Cleaned data saved to `data/processed/`

**Assumptions**:
- Handles missing values via forward fill
- Removes outliers beyond 5 standard deviations
- Ensures monotonic datetime index

```python
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict
from src.utils.logger import logger
from src.utils.time_utils import ensure_datetime_index, resample_ohlcv

class DataPreprocessor:
    """Preprocess raw market data"""
    
    def __init__(self):
        self.raw_dir = Path("data/raw")
        self.processed_dir = Path("data/processed")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
    def clean_ohlcv(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean OHLCV data.
        
        Steps:
        1. Remove duplicates
        2. Handle missing values
        3. Remove extreme outliers
        4. Ensure proper OHLCV relationships
        
        Args:
            df: Raw OHLCV DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        
        # Ensure datetime index
        df = ensure_datetime_index(df)
        
        # Remove duplicates
        df = df[~df.index.duplicated(keep='first')]
        
        # Sort by index
        df = df.sort_index()
        
        # Forward fill missing values (max 3 periods)
        df = df.fillna(method='ffill', limit=3)
        
        # Remove remaining NaN rows
        df = df.dropna()
        
        # Remove extreme outliers (>5 std devs)
        for col in ['open', 'high', 'low', 'close']:
            if col in df.columns:
                mean = df[col].mean()
                std = df[col].std()
                df = df[np.abs(df[col] - mean) < 5 * std]
        
        # Ensure OHLC relationships
        if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
            # High should be max
            df['high'] = df[['open', 'high', 'low', 'close']].max(axis=1)
            # Low should be min
            df['low'] = df[['open', 'high', 'low', 'close']].min(axis=1)
        
        # Ensure positive volume
        if 'volume' in df.columns:
            df['volume'] = df['volume'].clip(lower=0)
        
        logger.info(f"Cleaned data: {len(df)} records")
        return df
    
    def add_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add basic preprocessing features"""
        df = df.copy()
        
        # Typical price
        if all(col in df.columns for col in ['high', 'low', 'close']):
            df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
        
        # Price range
        if all(col in df.columns for col in ['high', 'low']):
            df['price_range'] = df['high'] - df['low']
            df['price_range_pct'] = df['price_range'] / df['close']
        
        # Volume MA (if available)
        if 'volume' in df.columns:
            df['volume_ma_24h'] = df['volume'].rolling(24).mean()
        
        return df
    
    def process_symbol(self, symbol: str) -> pd.DataFrame:
        """
        Process single symbol.
        
        Args:
            symbol: Symbol name
            
        Returns:
            Processed DataFrame
        """
        logger.info(f"Processing {symbol}")
        
        # Load raw data
        raw_path = self.raw_dir / f"{symbol}.csv"
        if not raw_path.exists():
            logger.warning(f"Raw data not found: {raw_path}")
            return pd.DataFrame()
        
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        
        # Clean data
        df = self.clean_ohlcv(df)
        
        # Add basic features
        df = self.add_basic_features(df)
        
        # Save processed data
        output_path = self.processed_dir / f"{symbol}_processed.csv"
        df.to_csv(output_path)
        logger.info(f"Saved processed data: {output_path}")
        
        return df
    
    def process_all(self) -> Dict[str, pd.DataFrame]:
        """Process all symbols"""
        results = {}
        
        for raw_file in self.raw_dir.glob("*.csv"):
            symbol = raw_file.stem
            df = self.process_symbol(symbol)
            if not df.empty:
                results[symbol] = df
        
        logger.info(f"Processed {len(results)} symbols")
        return results

def main():
    """Main execution"""
    preprocessor = DataPreprocessor()
    preprocessor.process_all()
    logger.info("Preprocessing complete")

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/data/loaders.py

**Purpose**: Unified data loading interface for all pipeline components.

**Outputs**: Standardized DataFrames for downstream processing.

```python
import pandas as pd
from pathlib import Path
from typing import Optional, List
from src.utils.logger import logger

class DataLoader:
    """Load processed and feature data"""
    
    def __init__(self):
        self.processed_dir = Path("data/processed")
        self.features_dir = Path("data/features")
        
    def load_processed(self, symbol: str) -> pd.DataFrame:
        """
        Load processed data for symbol.
        
        Args:
            symbol: Symbol name
            
        Returns:
            Processed DataFrame
        """
        filepath = self.processed_dir / f"{symbol}_processed.csv"
        
        if not filepath.exists():
            raise FileNotFoundError(f"Processed data not found: {filepath}")
        
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        logger.info(f"Loaded processed data for {symbol}: {len(df)} records")
        return df
    
    def load_features(self, symbol: str) -> pd.DataFrame:
        """
        Load feature data for symbol.
        
        Args:
            symbol: Symbol name
            
        Returns:
            Features DataFrame
        """
        filepath = self.features_dir / f"{symbol}_features.csv"
        
        if not filepath.exists():
            raise FileNotFoundError(f"Feature data not found: {filepath}")
        
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        logger.info(f"Loaded features for {symbol}: {df.shape}")
        return df
    
    def load_all_processed(self) -> dict:
        """Load all processed data"""
        results = {}
        for filepath in self.processed_dir.glob("*_processed.csv"):
            symbol = filepath.stem.replace('_processed', '')
            results[symbol] = self.load_processed(symbol)
        return results
    
    def load_all_features(self) -> dict:
        """Load all feature data"""
        results = {}
        for filepath in self.features_dir.glob("*_features.csv"):
            symbol = filepath.stem.replace('_features', '')
            results[symbol] = self.load_features(symbol)
        return results

# Global loader instance
data_loader = DataLoader()
```

---

## 📁 FILE: src/features/build_features.py

**Purpose**: Engineer comprehensive features for anomaly detection.

**Inputs**: Processed data from `data/processed/`

**Outputs**: Feature sets saved to `data/features/`

**Assumptions**:
- Computes returns, volatility, volume metrics
- Uses parameters from params.yaml
- All features are aligned to same timeline

```python
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict
from src.data.loaders import data_loader
from src.pipeline.config_reader import config_reader
from src.utils.logger import logger

class FeatureBuilder:
    """Build features for anomaly detection"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.params = config['params']['features']
        self.output_dir = Path("data/features")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def compute_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute returns at multiple horizons"""
        df = df.copy()
        
        for period in self.params['return_periods']:
            df[f'return_{period}h'] = df['close'].pct_change(period)
            df[f'log_return_{period}h'] = np.log(df['close'] / df['close'].shift(period))
        
        return df
    
    def compute_volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rolling volatility metrics"""
        df = df.copy()
        window = self.params['volatility_window']
        
        # Simple volatility (std of returns)
        df['volatility'] = df['return_1h'].rolling(window).std()
        
        # Parkinson volatility (high-low)
        if all(col in df.columns for col in ['high', 'low']):
            hl_ratio = np.log(df['high'] / df['low'])
            df['parkinson_vol'] = hl_ratio.rolling(window).std() * np.sqrt(1 / (4 * np.log(2)))
        
        # Exponential weighted volatility
        df['ewm_volatility'] = df['return_1h'].ewm(span=window).std()
        
        return df
    
    def compute_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute volume-based features"""
        if 'volume' not in df.columns:
            return df
            
        df = df.copy()
        window = self.params['volume_window']
        
        # Volume statistics
        df['volume_ma'] = df['volume'].rolling(window).mean()
        df['volume_std'] = df['volume'].rolling(window).std()
        df['volume_zscore'] = (df['volume'] - df['volume_ma']) / (df['volume_std'] + 1e-8)
        
        # Volume delta
        df['volume_delta'] = df['volume'].diff()
        df['volume_pct_change'] = df['volume'].pct_change()
        
        # Volume-price metrics
        df['volume_price_corr'] = df['volume'].rolling(window).corr(df['close'])
        
        return df
    
    def compute_mad(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Median Absolute Deviation"""
        df = df.copy()
        window = self.params['mad_window']
        
        def rolling_mad(series, window):
            """Calculate rolling MAD"""
            return series.rolling(window).apply(
                lambda x: np.median(np.abs(x - np.median(x))),
                raw=True
            )
        
        # MAD for returns
        df['return_mad'] = rolling_mad(df['return_1h'], window)
        
        # MAD for prices
        df['price_mad'] = rolling_mad(df['close'], window)
        
        # MAD z-score
        median_return = df['return_1h'].rolling(window).median()
        df['mad_zscore'] = np.abs(df['return_1h'] - median_return) / (df['return_mad'] + 1e-8)
        
        return df
    
    def compute_bollinger(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Bollinger Bands features"""
        df = df.copy()
        
        # Use params from config (will be used by detector too)
        window = 20  # Standard Bollinger window
        num_std = 2.0
        
        # Bollinger bands on close price
        df['bb_ma'] = df['close'].rolling(window).mean()
        df['bb_std'] = df['close'].rolling(window).std()
        df['bb_upper'] = df['bb_ma'] + num_std * df['bb_std']
        df['bb_lower'] = df['bb_ma'] - num_std * df['bb_std']
        df['bb_width'] = df['bb_upper'] - df['bb_lower']
        df['bb_zscore'] = (df['close'] - df['bb_ma']) / (df['bb_std'] + 1e-8)
        
        # Bollinger position (0-1)
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_width'] + 1e-8)
        
        return df
    
    def compute_price_momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute momentum indicators"""
        df = df.copy()
        
        # Rate of change
        df['roc_12h'] = ((df['close'] - df['close'].shift(12)) / df['close'].shift(12)) * 100
        df['roc_24h'] = ((df['close'] - df['close'].shift(24)) / df['close'].shift(24)) * 100
        
        # Moving average convergence
        df['ema_12'] = df['close'].ewm(span=12).mean()
        df['ema_26'] = df['close'].ewm(span=26).mean()
        df['macd'] = df['ema_12'] - df['ema_26']
        
        return df
    
    def compute_microstructure(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute microstructure features"""
        df = df.copy()
        
        # Bid-ask proxy (high-low spread)
        if all(col in df.columns for col in ['high', 'low', 'close']):
            df['spread_proxy'] = (df['high'] - df['low']) / df['close']
            df['spread_ma'] = df['spread_proxy'].rolling(24).mean()
            df['spread_vol'] = df['spread_proxy'].rolling(24).std()
        
        # Amihud illiquidity (price impact per volume)
        if 'volume' in df.columns:
            df['illiquidity'] = np.abs(df['return_1h']) / (df['volume'] + 1e-8)
            df['illiquidity_ma'] = df['illiquidity'].rolling(24).mean()
        
        return df
    
    def build_features(self, symbol: str) -> pd.DataFrame:
        """
        Build complete feature set for a symbol.
        
        Args:
            symbol: Symbol name
            
        Returns:
            DataFrame with all features
        """
        logger.info(f"Building features for {symbol}")
        
        # Load processed data
        df = data_loader.load_processed(symbol)
        
        # Compute all feature groups
        df = self.compute_returns(df)
        df = self.compute_volatility(df)
        df = self.compute_volume_features(df)
        df = self.compute_mad(df)
        df = self.compute_bollinger(df)
        df = self.compute_price_momentum(df)
        df = self.compute_microstructure(df)
        
        # Drop initial NaN rows
        df = df.dropna()
        
        logger.info(f"Built {df.shape[1]} features, {len(df)} samples")
        
        # Save features
        output_path = self.output_dir / f"{symbol}_features.csv"
        df.to_csv(output_path)
        logger.info(f"Saved features: {output_path}")
        
        return df
    
    def build_all(self) -> Dict[str, pd.DataFrame]:
        """Build features for all symbols"""
        results = {}
        
        for symbol_data in data_loader.load_all_processed().keys():
            features = self.build_features(symbol_data)
            results[symbol_data] = features
        
        return results

def main():
    """Main execution"""
    config = config_reader.load_all()
    builder = FeatureBuilder(config)
    builder.build_all()
    logger.info("Feature building complete")

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/detectors/isolation_forest.py

**Purpose**: Main ML-based anomaly detector using Isolation Forest.

**Inputs**: Feature data from `data/features/`

**Outputs**: Anomaly scores and binary flags

**Assumptions**:
- Uses contamination parameter from params.yaml
- Returns anomaly scores in [0, 1] range
- Higher score = more anomalous

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest as SKIsolationForest
from pathlib import Path
from typing import Tuple, List
from src.data.loaders import data_loader
from src.pipeline.config_reader import config_reader
from src.utils.scaling import scale_features
from src.utils.logger import logger

class IsolationForestDetector:
    """Isolation Forest anomaly detector"""
    
    def __init__(self, config: dict):
        self.config = config
        self.params = config['params']['isolation_forest']
        self.model = None
        self.feature_cols = None
        self.scaler = None
        
    def select_features(self, df: pd.DataFrame) -> List[str]:
        """
        Select features for anomaly detection.
        
        Prioritize:
        - Returns at multiple horizons
        - Volatility metrics
        - Volume anomalies
        - Microstructure indicators
        
        Args:
            df: Feature DataFrame
            
        Returns:
            List of selected feature column names
        """
        feature_groups = [
            # Returns
            [c for c in df.columns if 'return_' in c and 'mad' not in c],
            # Volatility
            [c for c in df.columns if 'volatility' in c or 'parkinson' in c],
            # Volume
            ['volume_zscore', 'volume_pct_change'] if 'volume_zscore' in df.columns else [],
            # MAD
            ['mad_zscore'] if 'mad_zscore' in df.columns else [],
            # Bollinger
            ['bb_zscore', 'bb_position'] if 'bb_zscore' in df.columns else [],
            # Momentum
            ['roc_12h', 'roc_24h', 'macd'] if 'macd' in df.columns else [],
            # Microstructure
            ['spread_proxy', 'illiquidity'] if 'spread_proxy' in df.columns else []
        ]
        
        # Flatten and filter
        features = [f for group in feature_groups for f in group if f in df.columns]
        
        # Remove duplicates while preserving order
        features = list(dict.fromkeys(features))
        
        logger.info(f"Selected {len(features)} features for Isolation Forest")
        return features
    
    def fit(self, df: pd.DataFrame) -> 'IsolationForestDetector':
        """
        Fit Isolation Forest model.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            Self for chaining
        """
        # Select features
        self.feature_cols = self.select_features(df)
        X = df[self.feature_cols].copy()
        
        # Handle any remaining NaNs
        X = X.fillna(method='ffill').fillna(0)
        
        # Scale features
        X_scaled, self.scaler = scale_features(X, method='robust')
        
        # Initialize and fit model
        self.model = SKIsolationForest(
            n_estimators=self.params['n_estimators'],
            max_samples=self.params['max_samples'],
            contamination=self.params['contamination'],
            max_features=self.params['max_features'],
            bootstrap=self.params['bootstrap'],
            random_state=self.config['params']['random_state'],
            n_jobs=self.config['params']['n_jobs']
        )
        
        self.model.fit(X_scaled)
        logger.info("Isolation Forest model fitted")
        
        return self
    
    def predict(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict anomalies.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            Tuple of (anomaly_scores, binary_flags)
            - anomaly_scores: [0, 1] where 1 is most anomalous
            - binary_flags: 1 for anomaly, 0 for normal
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Prepare features
        X = df[self.feature_cols].copy()
        X = X.fillna(method='ffill').fillna(0)
        
        # Scale
        X_scaled = self.scaler.transform(X.values)
        
        # Predict
        # decision_function returns negative scores (more negative = more anomalous)
        raw_scores = self.model.decision_function(X_scaled)
        
        # Convert to [0, 1] range (higher = more anomalous)
        # Normalize using percentile-based approach
        anomaly_scores = 1 - (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-8)
        
        # Binary predictions
        predictions = self.model.predict(X_scaled)
        binary_flags = (predictions == -1).astype(int)
        
        return anomaly_scores, binary_flags
    
    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and predict in one step.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            DataFrame with anomaly scores and flags
        """
        self.fit(df)
        scores, flags = self.predict(df)
        
        result = pd.DataFrame({
            'isolation_forest_score': scores,
            'isolation_forest_flag': flags
        }, index=df.index)
        
        return result

def main():
    """Main execution for testing"""
    config = config_reader.load_all()
    detector = IsolationForestDetector(config)
    
    # Test on first available symbol
    features = data_loader.load_all_features()
    if features:
        symbol = list(features.keys())[0]
        df = features[symbol]
        
        result = detector.fit_predict(df)
        logger.info(f"Detected {result['isolation_forest_flag'].sum()} anomalies")
        print(result.describe())

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/detectors/rolling_mad.py

**Purpose**: Baseline real-time detector using rolling Median Absolute Deviation.

**Inputs**: Feature data

**Outputs**: MAD-based anomaly scores

**Assumptions**:
- Uses MAD as robust alternative to standard deviation
- Threshold from params.yaml
- Real-time friendly (only uses past data)

```python
import pandas as pd
import numpy as np
from typing import Tuple
from src.data.loaders import data_loader
from src.pipeline.config_reader import config_reader
from src.utils.logger import logger

class RollingMADDetector:
    """Rolling Median Absolute Deviation detector"""
    
    def __init__(self, config: dict):
        self.config = config
        self.params = config['params']['rolling_mad']
        
    def compute_mad(self, series: pd.Series, window: int) -> pd.Series:
        """
        Compute rolling MAD.
        
        Args:
            series: Input time series
            window: Rolling window size
            
        Returns:
            Rolling MAD series
        """
        def mad_func(x):
            if len(x) < 2:
                return np.nan
            median = np.median(x)
            return np.median(np.abs(x - median))
        
        return series.rolling(
            window=window,
            min_periods=self.params['min_periods']
        ).apply(mad_func, raw=True)
    
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalies using MAD.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            DataFrame with MAD scores and flags
        """
        logger.info("Running Rolling MAD detector")
        
        window = self.params['window']
        threshold_mult = self.params['threshold_multiplier']
        
        result = pd.DataFrame(index=df.index)
        
        # Compute MAD for returns
        if 'return_1h' in df.columns:
            returns = df['return_1h']
            
            # Rolling median
            rolling_median = returns.rolling(window, min_periods=self.params['min_periods']).median()
            
            # Rolling MAD
            rolling_mad = self.compute_mad(returns, window)
            
            # Deviation from median in MAD units
            deviation = np.abs(returns - rolling_median) / (rolling_mad + 1e-8)
            
            # Anomaly score (normalize to [0, 1])
            max_dev = 10.0  # Cap at 10 MADs
            result['rolling_mad_score'] = np.clip(deviation / max_dev, 0, 1)
            
            # Binary flag
            result['rolling_mad_flag'] = (deviation > threshold_mult).astype(int)
            
            # Store intermediate values for analysis
            result['mad_deviation'] = deviation
            result['rolling_mad'] = rolling_mad
            
        else:
            logger.warning("return_1h not found, MAD detector cannot run")
            result['rolling_mad_score'] = 0.0
            result['rolling_mad_flag'] = 0
        
        logger.info(f"MAD detector found {result['rolling_mad_flag'].sum()} anomalies")
        return result

def main():
    """Main execution for testing"""
    config = config_reader.load_all()
    detector = RollingMADDetector(config)
    
    # Test on first available symbol
    features = data_loader.load_all_features()
    if features:
        symbol = list(features.keys())[0]
        df = features[symbol]
        
        result = detector.detect(df)
        print(result.describe())

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/detectors/bollinger.py

**Purpose**: Classical Bollinger Bands Z-score detector.

**Inputs**: Feature data with price information

**Outputs**: Bollinger-based anomaly scores

**Assumptions**:
- Uses standard 20-period, 2-std Bollinger Bands
- Z-score threshold from params.yaml
- Detects price breakouts

```python
import pandas as pd
import numpy as np
from typing import Tuple
from src.data.loaders import data_loader
from src.pipeline.config_reader import config_reader
from src.utils.logger import logger

class BollingerDetector:
    """Bollinger Bands anomaly detector"""
    
    def __init__(self, config: dict):
        self.config = config
        self.params = config['params']['bollinger']
        
    def compute_bollinger_bands(self, prices: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """
        Compute Bollinger Bands.
        
        Args:
            prices: Price series
            
        Returns:
            Tuple of (middle_band, upper_band, lower_band, bandwidth)
        """
        window = self.params['window']
        num_std = self.params['num_std']
        
        # Middle band (SMA)
        middle_band = prices.rolling(window).mean()
        
        # Standard deviation
        std = prices.rolling(window).std()
        
        # Upper and lower bands
        upper_band = middle_band + num_std * std
        lower_band = middle_band - num_std * std
        
        # Bandwidth
        bandwidth = upper_band - lower_band
        
        return middle_band, upper_band, lower_band, bandwidth
    
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalies using Bollinger Bands.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            DataFrame with Bollinger scores and flags
        """
        logger.info("Running Bollinger detector")
        
        result = pd.DataFrame(index=df.index)
        
        if 'close' not in df.columns:
            logger.warning("close price not found, Bollinger detector cannot run")
            result['bollinger_score'] = 0.0
            result['bollinger_flag'] = 0
            return result
        
        # Compute Bollinger Bands
        middle, upper, lower, bandwidth = self.compute_bollinger_bands(df['close'])
        
        # Z-score (distance from middle band in standard deviations)
        std = bandwidth / (2 * self.params['num_std'])
        zscore = np.abs(df['close'] - middle) / (std + 1e-8)
        
        # Anomaly score (normalize to [0, 1])
        max_zscore = 5.0  # Cap at 5 standard deviations
        result['bollinger_score'] = np.clip(zscore / max_zscore, 0, 1)
        
        # Binary flag (beyond Bollinger bands)
        beyond_bands = (df['close'] > upper) | (df['close'] < lower)
        extreme_zscore = zscore > self.params['zscore_threshold']
        result['bollinger_flag'] = (beyond_bands & extreme_zscore).astype(int)
        
        # Store band information
        result['bb_middle'] = middle
        result['bb_upper'] = upper
        result['bb_lower'] = lower
        result['bb_zscore'] = zscore
        
        # Detect squeeze (low volatility period)
        bb_width_ma = bandwidth.rolling(20).mean()
        result['bb_squeeze'] = (bandwidth < bb_width_ma * 0.75).astype(int)
        
        logger.info(f"Bollinger detector found {result['bollinger_flag'].sum()} anomalies")
        return result

def main():
    """Main execution for testing"""
    config = config_reader.load_all()
    detector = BollingerDetector(config)
    
    # Test on first available symbol
    features = data_loader.load_all_features()
    if features:
        symbol = list(features.keys())[0]
        df = features[symbol]
        
        result = detector.detect(df)
        print(result.describe())

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/detectors/cusum.py

**Purpose**: CUSUM (Cumulative Sum) detector for regime shifts and shocks.

**Inputs**: Feature data with returns

**Outputs**: CUSUM-based change point detection

**Assumptions**:
- Detects sustained shifts in mean
- Parameters from params.yaml
- Resets after detection (optional)

```python
import pandas as pd
import numpy as np
from typing import Tuple, List
from src.data.loaders import data_loader
from src.pipeline.config_reader import config_reader
from src.utils.logger import logger

class CUSUMDetector:
    """CUSUM change point detector"""
    
    def __init__(self, config: dict):
        self.config = config
        self.params = config['params']['cusum']
        
    def cusum_detection(self, series: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Perform CUSUM detection.
        
        Args:
            series: Input time series
            
        Returns:
            Tuple of (positive_cusum, negative_cusum, binary_flags)
        """
        threshold = self.params['threshold']
        drift = self.params['drift']
        reset = self.params['reset_on_detection']
        
        # Initialize
        n = len(series)
        pos_cusum = np.zeros(n)
        neg_cusum = np.zeros(n)
        flags = np.zeros(n, dtype=int)
        
        # Compute mean for centering
        mean = series.mean()
        centered = series - mean
        
        # CUSUM algorithm
        for i in range(1, n):
            # Positive CUSUM (detects upward shift)
            pos_cusum[i] = max(0, pos_cusum[i-1] + centered.iloc[i] - drift)
            
            # Negative CUSUM (detects downward shift)
            neg_cusum[i] = max(0, neg_cusum[i-1] - centered.iloc[i] - drift)
            
            # Check for detection
            if pos_cusum[i] > threshold or neg_cusum[i] > threshold:
                flags[i] = 1
                
                # Reset if configured
                if reset:
                    pos_cusum[i] = 0
                    neg_cusum[i] = 0
        
        return (
            pd.Series(pos_cusum, index=series.index),
            pd.Series(neg_cusum, index=series.index),
            pd.Series(flags, index=series.index)
        )
    
    def detect(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect regime shifts using CUSUM.
        
        Args:
            df: Feature DataFrame
            
        Returns:
            DataFrame with CUSUM scores and flags
        """
        logger.info("Running CUSUM detector")
        
        result = pd.DataFrame(index=df.index)
        
        if 'return_1h' not in df.columns:
            logger.warning("return_1h not found, CUSUM detector cannot run")
            result['cusum_score'] = 0.0
            result['cusum_flag'] = 0
            return result
        
        # Run CUSUM on returns
        pos_cusum, neg_cusum, flags = self.cusum_detection(df['return_1h'])
        
        # Combined CUSUM statistic
        combined_cusum = pd.DataFrame({
            'pos': pos_cusum,
            'neg': neg_cusum
        }).max(axis=1)
        
        # Anomaly score (normalize to [0, 1])
        max_cusum = self.params['threshold'] * 2
        result['cusum_score'] = np.clip(combined_cusum / max_cusum, 0, 1)
        
        # Binary flag
        result['cusum_flag'] = flags.astype(int)
        
        # Store CUSUM components
        result['cusum_positive'] = pos_cusum
        result['cusum_negative'] = neg_cusum
        
        # Detect regime type
        result['regime_shift_type'] = 0  # 0: none, 1: upward, -1: downward
        result.loc[flags == 1, 'regime_shift_type'] = np.where(
            pos_cusum[flags == 1] > neg_cusum[flags == 1],
            1,  # upward shift
            -1  # downward shift
        )
        
        logger.info(f"CUSUM detector found {result['cusum_flag'].sum()} change points")
        return result

def main():
    """Main execution for testing"""
    config = config_reader.load_all()
    detector = CUSUMDetector(config)
    
    # Test on first available symbol
    features = data_loader.load_all_features()
    if features:
        symbol = list(features.keys())[0]
        df = features[symbol]
        
        result = detector.detect(df)
        print(result.describe())

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/detectors/score_fusion.py

**Purpose**: Fuse scores from all detectors into a composite anomaly score.

**Inputs**: Individual detector outputs

**Outputs**: Unified composite score

**Assumptions**:
- Weighted average based on params.yaml
- All scores in [0, 1] range
- Higher weight = more trusted detector

```python
import pandas as pd
import numpy as np
from typing import Dict
from src.utils.logger import logger

class ScoreFusion:
    """Fuse multiple anomaly detector scores"""
    
    def __init__(self, config: dict):
        self.config = config
        self.weights = config['params']['fusion']['weights']
        self.threshold = config['params']['fusion']['composite_threshold']
        
        # Normalize weights
        total_weight = sum(self.weights.values())
        self.weights = {k: v/total_weight for k, v in self.weights.items()}
        
        logger.info(f"Score fusion weights: {self.weights}")
    
    def fuse_scores(self, detector_results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Fuse scores from multiple detectors.
        
        Args:
            detector_results: Dictionary mapping detector name to results DataFrame
            
        Returns:
            DataFrame with composite scores and flags
        """
        # Collect all results
        all_dfs = []
        for detector_name, df in detector_results.items():
            all_dfs.append(df)
        
        # Merge all results
        result = pd.concat(all_dfs, axis=1)
        
        # Compute weighted composite score
        composite_score = pd.Series(0.0, index=result.index)
        
        for detector, weight in self.weights.items():
            score_col = f"{detector}_score"
            if score_col in result.columns:
                # Fill NaN with 0 (no anomaly)
                detector_score = result[score_col].fillna(0)
                composite_score += weight * detector_score
            else:
                logger.warning(f"Score column {score_col} not found")
        
        result['composite_score'] = composite_score
        
        # Composite binary flag
        result['composite_flag'] = (composite_score > self.threshold).astype(int)
        
        # Voting-based flag (majority vote)
        flag_cols = [c for c in result.columns if c.endswith('_flag') and c != 'composite_flag']
        if flag_cols:
            result['vote_count'] = result[flag_cols].sum(axis=1)
            result['vote_flag'] = (result['vote_count'] >= len(flag_cols) / 2).astype(int)
        
        # Anomaly intensity (how many detectors agree)
        if flag_cols:
            result['anomaly_intensity'] = result[flag_cols].sum(axis=1) / len(flag_cols)
        
        logger.info(f"Composite score computed: {result['composite_flag'].sum()} anomalies detected")
        
        return result
    
    def get_detector_agreement(self, result: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze detector agreement.
        
        Args:
            result: Fused results DataFrame
            
        Returns:
            Agreement statistics
        """
        flag_cols = [c for c in result.columns if c.endswith('_flag')]
        
        # Pairwise agreement matrix
        agreement = pd.DataFrame(
            index=flag_cols,
            columns=flag_cols,
            dtype=float
        )
        
        for col1 in flag_cols:
            for col2 in flag_cols:
                if col1 == col2:
                    agreement.loc[col1, col2] = 1.0
                else:
                    # Jaccard similarity
                    intersection = (result[col1] & result[col2]).sum()
                    union = (result[col1] | result[col2]).sum()
                    agreement.loc[col1, col2] = intersection / (union + 1e-8)
        
        return agreement

def main():
    """Main execution for testing"""
    from src.pipeline.config_reader import config_reader
    from src.data.loaders import data_loader
    from src.detectors.isolation_forest import IsolationForestDetector
    from src.detectors.rolling_mad import RollingMADDetector
    from src.detectors.bollinger import BollingerDetector
    from src.detectors.cusum import CUSUMDetector
    
    config = config_reader.load_all()
    
    # Load features
    features = data_loader.load_all_features()
    if not features:
        logger.error("No features found")
        return
    
    symbol = list(features.keys())[0]
    df = features[symbol]
    
    # Run all detectors
    if_detector = IsolationForestDetector(config)
    mad_detector = RollingMADDetector(config)
    bb_detector = BollingerDetector(config)
    cusum_detector = CUSUMDetector(config)
    
    results = {
        'isolation_forest': if_detector.fit_predict(df),
        'rolling_mad': mad_detector.detect(df),
        'bollinger': bb_detector.detect(df),
        'cusum': cusum_detector.detect(df)
    }
    
    # Fuse scores
    fusion = ScoreFusion(config)
    fused = fusion.fuse_scores(results)
    
    print(fused[['composite_score', 'composite_flag', 'anomaly_intensity']].describe())

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/classification/classifier.py

**Purpose**: Classify anomalies into specific types.

**Inputs**: Fused detector results + features

**Outputs**: Anomaly classifications

**Classifications**:
- High-volatility spike
- Volume anomaly
- Micro-structure irregularity
- Mixed anomaly

```python
import pandas as pd
import numpy as np
from typing import Dict, List
from src.utils.logger import logger

class AnomalyClassifier:
    """Classify detected anomalies into specific types"""
    
    def __init__(self, config: dict):
        self.config = config
        self.class_params = config['params']['classification']
        self.thresholds = config['thresholds']
        
    def classify_volatility_spike(self, df: pd.DataFrame, asset_type: str) -> pd.Series:
        """
        Detect high-volatility spikes.
        
        Args:
            df: DataFrame with features
            asset_type: 'crypto' or 'forex'
            
        Returns:
            Binary series indicating volatility spikes
        """
        threshold = self.thresholds[asset_type]['volatility_high']
        
        # Check absolute returns
        if 'return_1h' in df.columns:
            high_return = np.abs(df['return_1h']) > threshold
        else:
            high_return = pd.Series(False, index=df.index)
        
        # Check volatility metrics
        if 'volatility' in df.columns:
            vol_threshold = df['volatility'].quantile(0.95)
            high_vol = df['volatility'] > vol_threshold
        else:
            high_vol = pd.Series(False, index=df.index)
        
        # Combine conditions
        volatility_spike = high_return | high_vol
        
        return volatility_spike.astype(int)
    
    def classify_volume_anomaly(self, df: pd.DataFrame, asset_type: str) -> pd.Series:
        """
        Detect volume anomalies.
        
        Args:
            df: DataFrame with features
            asset_type: 'crypto' or 'forex'
            
        Returns:
            Binary series indicating volume anomalies
        """
        threshold = self.thresholds[asset_type]['volume_multiplier']
        
        if 'volume_zscore' not in df.columns:
            return pd.Series(0, index=df.index)
        
        # Extreme volume deviation
        volume_anomaly = np.abs(df['volume_zscore']) > threshold
        
        return volume_anomaly.astype(int)
    
    def classify_microstructure(self, df: pd.DataFrame) -> pd.Series:
        """
        Detect microstructure irregularities.
        
        Args:
            df: DataFrame with features
            
        Returns:
            Binary series indicating microstructure anomalies
        """
        microstructure_flags = []
        
        # Abnormal spread
        if 'spread_proxy' in df.columns and 'spread_ma' in df.columns:
            spread_spike = df['spread_proxy'] > 3 * df['spread_ma']
            microstructure_flags.append(spread_spike)
        
        # Illiquidity spike
        if 'illiquidity' in df.columns and 'illiquidity_ma' in df.columns:
            illiq_spike = df['illiquidity'] > 3 * df['illiquidity_ma']
            microstructure_flags.append(illiq_spike)
        
        # Combine microstructure signals
        if microstructure_flags:
            microstructure = pd.concat(microstructure_flags, axis=1).any(axis=1)
        else:
            microstructure = pd.Series(False, index=df.index)
        
        return microstructure.astype(int)
    
    def classify_anomalies(self, fused_results: pd.DataFrame, features: pd.DataFrame, asset_type: str) -> pd.DataFrame:
        """
        Classify all detected anomalies.
        
        Args:
            fused_results: Fused detector results
            features: Original features DataFrame
            asset_type: 'crypto' or 'forex'
            
        Returns:
            DataFrame with classification columns
        """
        logger.info(f"Classifying anomalies for {asset_type}")
        
        result = fused_results.copy()
        
        # Only classify where anomaly is detected
        anomaly_mask = result['composite_flag'] == 1
        
        # Initialize classification columns
        result['class_volatility_spike'] = 0
        result['class_volume_anomaly'] = 0
        result['class_microstructure'] = 0
        result['class_mixed'] = 0
        result['classification'] = 'normal'
        
        if anomaly_mask.sum() == 0:
            logger.info("No anomalies to classify")
            return result
        
        # Compute classification flags
        vol_spike = self.classify_volatility_spike(features, asset_type)
        vol_anomaly = self.classify_volume_anomaly(features, asset_type)
        micro_anomaly = self.classify_microstructure(features)
        
        # Apply classifications only to detected anomalies
        result.loc[anomaly_mask, 'class_volatility_spike'] = vol_spike[anomaly_mask]
        result.loc[anomaly_mask, 'class_volume_anomaly'] = vol_anomaly[anomaly_mask]
        result.loc[anomaly_mask, 'class_microstructure'] = micro_anomaly[anomaly_mask]
        
        # Count active classifications
        class_cols = ['class_volatility_spike', 'class_volume_anomaly', 'class_microstructure']
        result['class_count'] = result[class_cols].sum(axis=1)
        
        # Assign primary classification
        result.loc[result['class_count'] > 1, 'class_mixed'] = 1
        result.loc[result['class_count'] > 1, 'classification'] = 'mixed'
        
        result.loc[(result['class_volatility_spike'] == 1) & (result['class_count'] == 1), 'classification'] = 'volatility_spike'
        result.loc[(result['class_volume_anomaly'] == 1) & (result['class_count'] == 1), 'classification'] = 'volume_anomaly'
        result.loc[(result['class_microstructure'] == 1) & (result['class_count'] == 1), 'classification'] = 'microstructure'
        
        # Statistics
        classification_counts = result['classification'].value_counts()
        logger.info(f"Classification breakdown:\n{classification_counts}")
        
        return result

def main():
    """Main execution for testing"""
    from src.pipeline.config_reader import config_reader
    from src.data.loaders import data_loader
    
    config = config_reader.load_all()
    classifier = AnomalyClassifier(config)
    
    # This would normally be called from the pipeline
    logger.info("Classifier initialized successfully")

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/visualization/plots.py

**Purpose**: Generate all visualizations for anomaly detection results.

**Outputs**: 
- Timeline charts
- Heatmaps
- Price-volume-volatility comparisons

**Assumptions**:
- Saves plots to `reports/plots/`
- Uses configuration from params.yaml

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Optional
from src.utils.logger import logger

class AnomalyVisualizer:
    """Visualize anomaly detection results"""
    
    def __init__(self, config: dict):
        self.config = config
        self.viz_params = config['params']['visualization']
        self.output_dir = Path("reports/plots")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use(self.viz_params['style'])
        sns.set_palette("husl")
        
    def plot_anomaly_timeline(self, df: pd.DataFrame, features: pd.DataFrame, symbol: str) -> None:
        """
        Plot anomaly timeline with price and scores.
        
        Args:
            df: Fused results with anomaly scores
            features: Original features
            symbol: Symbol name
        """
        fig, axes = plt.subplots(4, 1, figsize=self.viz_params['figsize'], sharex=True)
        
        # Plot 1: Price with anomalies
        ax1 = axes[0]
        ax1.plot(features.index, features['close'], label='Close Price', color='blue', alpha=0.7)
        
        # Highlight anomalies
        anomaly_idx = df[df['composite_flag'] == 1].index
        if len(anomaly_idx) > 0:
            ax1.scatter(anomaly_idx, features.loc[anomaly_idx, 'close'], 
                       color='red', s=50, label='Anomaly', zorder=5, alpha=0.7)
        
        ax1.set_ylabel('Price')
        ax1.set_title(f'{symbol} - Anomaly Detection Timeline')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Individual detector scores
        ax2 = axes[1]
        score_cols = [c for c in df.columns if c.endswith('_score') and c != 'composite_score']
        for col in score_cols:
            detector_name = col.replace('_score', '').replace('_', ' ').title()
            ax2.plot(df.index, df[col], label=detector_name, alpha=0.7)
        
        ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Mid Threshold')
        ax2.set_ylabel('Anomaly Score')
        ax2.set_ylim(0, 1)
        ax2.legend(loc='upper right', fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Composite score
        ax3 = axes[2]
        ax3.fill_between(df.index, 0, df['composite_score'], alpha=0.3, color='purple')
        ax3.plot(df.index, df['composite_score'], color='purple', label='Composite Score')
        
        threshold = self.config['params']['fusion']['composite_threshold']
        ax3.axhline(y=threshold, color='red', linestyle='--', label=f'Threshold ({threshold})')
        
        ax3.set_ylabel('Composite Score')
        ax3.set_ylim(0, 1)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Volume
        ax4 = axes[3]
        if 'volume' in features.columns:
            ax4.bar(features.index, features['volume'], alpha=0.5, color='green', label='Volume')
            ax4.set_ylabel('Volume')
            ax4.legend()
        
        ax4.set_xlabel('Date')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        output_path = self.output_dir / f"{symbol}_timeline.png"
        plt.savefig(output_path, dpi=self.viz_params['dpi'], bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved timeline plot: {output_path}")
    
    def plot_anomaly_heatmap(self, df: pd.DataFrame, symbol: str) -> None:
        """
        Plot heatmap of anomaly intensities over time.
        
        Args:
            df: Fused results
            symbol: Symbol name
        """
        # Prepare data for heatmap
        detector_scores = df[[c for c in df.columns if c.endswith('_score')]].copy()
        
        # Resample to daily for better visualization
        daily_scores = detector_scores.resample('D').mean()
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(16, 6))
        
        # Transpose for better layout
        sns.heatmap(daily_scores.T, cmap='YlOrRd', vmin=0, vmax=1, 
                   cbar_kws={'label': 'Anomaly Score'}, ax=ax)
        
        # Clean up labels
        yticks = [label.get_text().replace('_score', '').replace('_', ' ').title() 
                 for label in ax.get_yticklabels()]
        ax.set_yticklabels(yticks, rotation=0)
        
        ax.set_title(f'{symbol} - Anomaly Intensity Heatmap (Daily Aggregation)')
        ax.set_xlabel('Date')
        ax.set_ylabel('Detector')
        
        plt.tight_layout()
        
        # Save
        output_path = self.output_dir / f"{symbol}_heatmap.png"
        plt.savefig(output_path, dpi=self.viz_params['dpi'], bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved heatmap: {output_path}")
    
    def plot_price_volume_volatility(self, df: pd.DataFrame, features: pd.DataFrame, symbol: str) -> None:
        """
        Plot comprehensive price, volume, and volatility comparison.
        
        Args:
            df: Fused results
            features: Original features
            symbol: Symbol name
        """
        fig = plt.figure(figsize=self.viz_params['figsize'])
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # Get anomaly points
        anomalies = df[df['composite_flag'] == 1]
        
        # Plot 1: Price with Bollinger Bands
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(features.index, features['close'], label='Close Price', color='blue')
        
        if 'bb_upper' in df.columns:
            ax1.plot(df.index, df['bb_upper'], 'g--', alpha=0.5, label='BB Upper')
            ax1.plot(df.index, df['bb_lower'], 'g--', alpha=0.5, label='BB Lower')
            ax1.fill_between(df.index, df['bb_lower'], df['bb_upper'], alpha=0.1, color='green')
        
        if len(anomalies) > 0:
            ax1.scatter(anomalies.index, features.loc[anomalies.index, 'close'],
                       color='red', s=100, label='Anomaly', zorder=5, alpha=0.7)
        
        ax1.set_title(f'{symbol} - Price with Anomalies')
        ax1.set_ylabel('Price')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Returns distribution
        ax2 = fig.add_subplot(gs[1, 0])
        if 'return_1h' in features.columns:
            returns = features['return_1h'].dropna()
            ax2.hist(returns, bins=50, alpha=0.7, color='blue', edgecolor='black')
            
            # Mark anomalous returns
            if len(anomalies) > 0:
                anom_returns = features.loc[anomalies.index, 'return_1h'].dropna()
                ax2.hist(anom_returns, bins=20, alpha=0.7, color='red', label='Anomalies')
            
            ax2.set_title('Returns Distribution')
            ax2.set_xlabel('Return')
            ax2.set_ylabel('Frequency')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # Plot 3: Volatility over time
        ax3 = fig.add_subplot(gs[1, 1])
        if 'volatility' in features.columns:
            ax3.plot(features.index, features['volatility'], color='orange', label='Volatility')
            ax3.fill_between(features.index, 0, features['volatility'], alpha=0.3, color='orange')
            
            if len(anomalies) > 0:
                ax3.scatter(anomalies.index, features.loc[anomalies.index, 'volatility'],
                           color='red', s=50, zorder=5, alpha=0.7)
            
            ax3.set_title('Volatility Timeline')
            ax3.set_ylabel('Volatility')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Plot 4: Volume analysis
        ax4 = fig.add_subplot(gs[2, 0])
        if 'volume' in features.columns:
            ax4.bar(features.index, features['volume'], alpha=0.5, color='green', label='Volume')
            
            if 'volume_ma' in features.columns:
                ax4.plot(features.index, features['volume_ma'], color='darkgreen', 
                        linewidth=2, label='Volume MA')
            
            ax4.set_title('Volume Analysis')
            ax4.set_ylabel('Volume')
            ax4.set_xlabel('Date')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        # Plot 5: Classification breakdown
        ax5 = fig.add_subplot(gs[2, 1])
        if 'classification' in df.columns:
            class_counts = df[df['classification'] != 'normal']['classification'].value_counts()
            
            if len(class_counts) > 0:
                colors = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4']
                ax5.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%',
                       colors=colors[:len(class_counts)], startangle=90)
                ax5.set_title('Anomaly Classification Breakdown')
        
        plt.suptitle(f'{symbol} - Comprehensive Analysis', fontsize=16, y=0.995)
        
        # Save
        output_path = self.output_dir / f"{symbol}_comprehensive.png"
        plt.savefig(output_path, dpi=self.viz_params['dpi'], bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved comprehensive plot: {output_path}")
    
    def plot_detector_comparison(self, df: pd.DataFrame, symbol: str) -> None:
        """
        Compare detector performance.
        
        Args:
            df: Fused results
            symbol: Symbol name
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Detector flags comparison
        ax1 = axes[0, 0]
        flag_cols = [c for c in df.columns if c.endswith('_flag') and 'composite' not in c and 'vote' not in c]
        flag_sums = df[flag_cols].sum()
        flag_names = [c.replace('_flag', '').replace('_', ' ').title() for c in flag_cols]
        
        ax1.barh(flag_names, flag_sums.values, color='steelblue')
        ax1.set_xlabel('Number of Anomalies Detected')
        ax1.set_title('Detector Comparison - Total Detections')
        ax1.grid(True, alpha=0.3, axis='x')
        
        # Score distributions
        ax2 = axes[0, 1]
        score_cols = [c for c in df.columns if c.endswith('_score') and c != 'composite_score']
        df[score_cols].boxplot(ax=ax2)
        ax2.set_xticklabels([c.replace('_score', '').replace('_', '\n').title() 
                             for c in score_cols], rotation=0, fontsize=8)
        ax2.set_ylabel('Anomaly Score')
        ax2.set_title('Score Distribution by Detector')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Temporal detection pattern
        ax3 = axes[1, 0]
        daily_flags = df[flag_cols].resample('D').sum()
        daily_flags.plot(ax=ax3, marker='o', markersize=3)
        ax3.set_ylabel('Daily Anomaly Count')
        ax3.set_title('Temporal Detection Pattern')
        ax3.legend([c.replace('_flag', '').replace('_', ' ').title() for c in flag_cols], 
                  fontsize=8, loc='upper left')
        ax3.grid(True, alpha=0.3)
        
        # Correlation heatmap
        ax4 = axes[1, 1]
        score_corr = df[score_cols].corr()
        sns.heatmap(score_corr, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, ax=ax4, cbar_kws={'label': 'Correlation'})
        ax4.set_title('Detector Score Correlation')
        
        plt.suptitle(f'{symbol} - Detector Comparison', fontsize=14)
        plt.tight_layout()
        
        # Save
        output_path = self.output_dir / f"{symbol}_detector_comparison.png"
        plt.savefig(output_path, dpi=self.viz_params['dpi'], bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved detector comparison: {output_path}")
    
    def generate_all_plots(self, df: pd.DataFrame, features: pd.DataFrame, symbol: str) -> None:
        """
        Generate all visualization types.
        
        Args:
            df: Fused results
            features: Original features
            symbol: Symbol name
        """
        logger.info(f"Generating all plots for {symbol}")
        
        self.plot_anomaly_timeline(df, features, symbol)
        self.plot_anomaly_heatmap(df, symbol)
        self.plot_price_volume_volatility(df, features, symbol)
        self.plot_detector_comparison(df, symbol)
        
        logger.info(f"All plots generated for {symbol}")

def main():
    """Main execution for testing"""
    from src.pipeline.config_reader import config_reader
    
    config = config_reader.load_all()
    visualizer = AnomalyVisualizer(config)
    
    logger.info("Visualizer initialized successfully")

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/pipeline/full_pipeline.py

**Purpose**: Complete pipeline orchestration for single symbol.

**Inputs**: Symbol name

**Outputs**: Complete analysis results

**Flow**: Data → Features → Detectors → Fusion → Classification → Visualization

```python
import pandas as pd
from pathlib import Path
from typing import Dict
from src.data.loaders import data_loader
from src.features.build_features import FeatureBuilder
from src.detectors.isolation_forest import IsolationForestDetector
from src.detectors.rolling_mad import RollingMADDetector
from src.detectors.bollinger import BollingerDetector
from src.detectors.cusum import CUSUMDetector
from src.detectors.score_fusion import ScoreFusion
from src.classification.classifier import AnomalyClassifier
from src.visualization.plots import AnomalyVisualizer
from src.utils.logger import logger

class AnomalyDetectionPipeline:
    """Complete anomaly detection pipeline"""
    
    def __init__(self, config: dict):
        self.config = config
        self.output_dir = Path("reports/anomalies")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.feature_builder = FeatureBuilder(config)
        self.if_detector = IsolationForestDetector(config)
        self.mad_detector = RollingMADDetector(config)
        self.bb_detector = BollingerDetector(config)
        self.cusum_detector = CUSUMDetector(config)
        self.fusion = ScoreFusion(config)
        self.classifier = AnomalyClassifier(config)
        self.visualizer = AnomalyVisualizer(config)
    
    def run_symbol(self, symbol: str, asset_type: str) -> pd.DataFrame:
        """
        Run complete pipeline for a single symbol.
        
        Args:
            symbol: Symbol name
            asset_type: 'crypto' or 'forex'
            
        Returns:
            Complete results DataFrame
        """
        logger.info(f"=" * 80)
        logger.info(f"Running pipeline for {symbol} ({asset_type})")
        logger.info(f"=" * 80)
        
        try:
            # Load features
            logger.info("Step 1: Loading features")
            features = data_loader.load_features(symbol)
            logger.info(f"Loaded features: {features.shape}")
            
            # Run detectors
            logger.info("Step 2: Running anomaly detectors")
            
            logger.info("  - Isolation Forest")
            if_results = self.if_detector.fit_predict(features)
            
            logger.info("  - Rolling MAD")
            mad_results = self.mad_detector.detect(features)
            
            logger.info("  - Bollinger Bands")
            bb_results = self.bb_detector.detect(features)
            
            logger.info("  - CUSUM")
            cusum_results = self.cusum_detector.detect(features)
            
            # Fuse scores
            logger.info("Step 3: Fusing detector scores")
            detector_results = {
                'isolation_forest': if_results,
                'rolling_mad': mad_results,
                'bollinger': bb_results,
                'cusum': cusum_results
            }
            fused_results = self.fusion.fuse_scores(detector_results)
            
            # Classify anomalies
            logger.info("Step 4: Classifying anomalies")
            classified_results = self.classifier.classify_anomalies(
                fused_results, features, asset_type
            )
            
            # Generate visualizations
            logger.info("Step 5: Generating visualizations")
            self.visualizer.generate_all_plots(classified_results, features, symbol)
            
            # Save results
            logger.info("Step 6: Saving results")
            output_path = self.output_dir / f"{symbol}_anomalies.csv"
            classified_results.to_csv(output_path)
            logger.info(f"Saved results: {output_path}")
            
            # Generate summary report
            self.generate_summary(symbol, classified_results, features)
            
            logger.info(f"Pipeline complete for {symbol}")
            return classified_results
            
        except Exception as e:
            logger.error(f"Error processing {symbol}: {e}", exc_info=True)
            raise
    
    def generate_summary(self, symbol: str, results: pd.DataFrame, features: pd.DataFrame) -> None:
        """
        Generate text summary report.
        
        Args:
            symbol: Symbol name
            results: Pipeline results
            features: Original features
        """
        summary_path = self.output_dir / f"{symbol}_summary.txt"
        
        with open(summary_path, 'w') as f:
            f.write(f"{'='*80}\n")
            f.write(f"ANOMALY DETECTION SUMMARY: {symbol}\n")
            f.write(f"{'='*80}\n\n")
            
            # Overview
            f.write(f"Analysis Period: {features.index[0]} to {features.index[-1]}\n")
            f.write(f"Total Observations: {len(features)}\n")
            f.write(f"Total Anomalies Detected: {results['composite_flag'].sum()}\n")
            f.write(f"Anomaly Rate: {results['composite_flag'].mean()*100:.2f}%\n\n")
            
            # Detector breakdown
            f.write("DETECTOR BREAKDOWN:\n")
            f.write("-" * 40 + "\n")
            detector_flags = [c for c in results.columns if c.endswith('_flag') and 
                            'composite' not in c and 'vote' not in c and 'class' not in c]
            for flag_col in detector_flags:
                detector_name = flag_col.replace('_flag', '').replace('_', ' ').title()
                count = results[flag_col].sum()
                rate = results[flag_col].mean() * 100
                f.write(f"{detector_name:20s}: {count:6d} ({rate:5.2f}%)\n")
            
            f.write("\n")
            
            # Classification breakdown
            if 'classification' in results.columns:
                f.write("ANOMALY CLASSIFICATION:\n")
                f.write("-" * 40 + "\n")
                class_counts = results[results['classification'] != 'normal']['classification'].value_counts()
                for class_name, count in class_counts.items():
                    f.write(f"{class_name:20s}: {count:6d}\n")
                
                f.write("\n")
            
            # Score statistics
            f.write("ANOMALY SCORE STATISTICS:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Mean Composite Score: {results['composite_score'].mean():.4f}\n")
            f.write(f"Max Composite Score:  {results['composite_score'].max():.4f}\n")
            f.write(f"95th Percentile:      {results['composite_score'].quantile(0.95):.4f}\n\n")
            
            # Top anomalies
            f.write("TOP 10 ANOMALIES:\n")
            f.write("-" * 40 + "\n")
            top_anomalies = results.nlargest(10, 'composite_score')
            for idx, row in top_anomalies.iterrows():
                f.write(f"{idx}: Score={row['composite_score']:.4f}, "
                       f"Class={row.get('classification', 'N/A')}\n")
        
        logger.info(f"Saved summary report: {summary_path}")

def main():
    """Main execution for testing"""
    from src.pipeline.config_reader import config_reader
    
    config = config_reader.load_all()
    pipeline = AnomalyDetectionPipeline(config)
    
    # Test on first symbol
    symbols = config['symbols']['symbols']
    if symbols:
        symbol_config = symbols[0]
        pipeline.run_symbol(symbol_config['symbol'], symbol_config['type'])

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: src/pipeline/run_all.py

**Purpose**: Main entry point - runs complete pipeline for all symbols.

**Execution**: `python src/pipeline/run_all.py`

```python
import time
from pathlib import Path
from src.pipeline.config_reader import config_reader
from src.pipeline.full_pipeline import AnomalyDetectionPipeline
from src.data.fetch_data import DataFetcher
from src.data.preprocess import DataPreprocessor
from src.features.build_features import FeatureBuilder
from src.utils.logger import setup_logger, logger

def main():
    """Main pipeline execution"""
    
    start_time = time.time()
    
    logger.info("="*80)

def generate_cross_symbol_summary(results: dict, config: dict) -> None:
    """
    Generate summary comparing all symbols.
    
    Args:
        results: Dictionary of results per symbol
        config: Configuration dictionary
    """
    import pandas as pd
    
    summary_path = Path("reports/cross_symbol_summary.txt")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("CROSS-SYMBOL ANOMALY DETECTION SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        # Comparison table
        f.write("SYMBOL COMPARISON:\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Symbol':<15} {'Total Obs':<12} {'Anomalies':<12} {'Rate %':<10} {'Avg Score':<12}\n")
        f.write("-"*80 + "\n")
        
        for symbol, df in results.items():
            total = len(df)
            anomalies = df['composite_flag'].sum()
            rate = df['composite_flag'].mean() * 100
            avg_score = df['composite_score'].mean()
            f.write(f"{symbol:<15} {total:<12} {anomalies:<12} {rate:<10.2f} {avg_score:<12.4f}\n")
        
        f.write("\n")
        
        # Classification breakdown by symbol
        f.write("CLASSIFICATION BREAKDOWN BY SYMBOL:\n")
        f.write("-"*80 + "\n")
        
        for symbol, df in results.items():
            f.write(f"\n{symbol}:\n")
            if 'classification' in df.columns:
                class_counts = df[df['classification'] != 'normal']['classification'].value_counts()
                for class_name, count in class_counts.items():
                    f.write(f"  {class_name:<25s}: {count:6d}\n")
    
    logger.info(f"Saved cross-symbol summary: {summary_path}")

if __name__ == "__main__":
    main()
```

---

## 📁 FILE: tests/test_isolation_forest.py

**Purpose**: Unit tests for Isolation Forest detector.

```python
import pytest
import pandas as pd
import numpy as np
from src.detectors.isolation_forest import IsolationForestDetector
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    """Load test configuration"""
    return config_reader.load_all()

@pytest.fixture
def sample_features():
    """Create sample feature data"""
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=1000, freq='1h')
    
    df = pd.DataFrame({
        'close': 100 + np.cumsum(np.random.randn(1000) * 0.5),
        'return_1h': np.random.randn(1000) * 0.02,
        'return_4h': np.random.randn(1000) * 0.04,
        'volatility': np.abs(np.random.randn(1000) * 0.01),
        'volume_zscore': np.random.randn(1000),
        'mad_zscore': np.abs(np.random.randn(1000)),
        'bb_zscore': np.random.randn(1000),
        'bb_position': np.random.rand(1000)
    }, index=dates)
    
    # Add some anomalies
    anomaly_indices = np.random.choice(1000, 50, replace=False)
    df.loc[df.index[anomaly_indices], 'return_1h'] = np.random.randn(50) * 0.10
    
    return df

def test_detector_initialization(config):
    """Test detector can be initialized"""
    detector = IsolationForestDetector(config)
    assert detector is not None
    assert detector.model is None  # Not fitted yet

def test_feature_selection(config, sample_features):
    """Test feature selection"""
    detector = IsolationForestDetector(config)
    features = detector.select_features(sample_features)
    
    assert len(features) > 0
    assert all(f in sample_features.columns for f in features)

def test_fit(config, sample_features):
    """Test model fitting"""
    detector = IsolationForestDetector(config)
    detector.fit(sample_features)
    
    assert detector.model is not None
    assert detector.scaler is not None
    assert detector.feature_cols is not None

def test_predict(config, sample_features):
    """Test prediction"""
    detector = IsolationForestDetector(config)
    detector.fit(sample_features)
    
    scores, flags = detector.predict(sample_features)
    
    assert len(scores) == len(sample_features)
    assert len(flags) == len(sample_features)
    assert all(0 <= s <= 1 for s in scores)
    assert all(f in [0, 1] for f in flags)

def test_fit_predict(config, sample_features):
    """Test combined fit and predict"""
    detector = IsolationForestDetector(config)
    result = detector.fit_predict(sample_features)
    
    assert 'isolation_forest_score' in result.columns
    assert 'isolation_forest_flag' in result.columns
    assert len(result) == len(sample_features)

def test_anomaly_detection(config, sample_features):
    """Test that anomalies are detected"""
    detector = IsolationForestDetector(config)
    result = detector.fit_predict(sample_features)
    
    # Should detect some anomalies
    assert result['isolation_forest_flag'].sum() > 0
    
    # Scores should vary
    assert result['isolation_forest_score'].std() > 0
```

---

## 📁 FILE: tests/test_rolling_mad.py

**Purpose**: Unit tests for Rolling MAD detector.

```python
import pytest
import pandas as pd
import numpy as np
from src.detectors.rolling_mad import RollingMADDetector
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    return config_reader.load_all()

@pytest.fixture
def sample_features():
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=500, freq='1h')
    
    returns = np.random.randn(500) * 0.01
    # Add anomalies
    returns[100] = 0.10
    returns[200] = -0.08
    returns[300] = 0.12
    
    df = pd.DataFrame({
        'return_1h': returns,
        'close': 100 + np.cumsum(returns)
    }, index=dates)
    
    return df

def test_mad_computation(config, sample_features):
    """Test MAD computation"""
    detector = RollingMADDetector(config)
    
    mad = detector.compute_mad(sample_features['return_1h'], window=24)
    assert len(mad) == len(sample_features)
    assert not mad.isna().all()

def test_detect(config, sample_features):
    """Test anomaly detection"""
    detector = RollingMADDetector(config)
    result = detector.detect(sample_features)
    
    assert 'rolling_mad_score' in result.columns
    assert 'rolling_mad_flag' in result.columns
    assert len(result) == len(sample_features)

def test_anomaly_flagging(config, sample_features):
    """Test that extreme returns are flagged"""
    detector = RollingMADDetector(config)
    result = detector.detect(sample_features)
    
    # Should detect the inserted anomalies
    assert result['rolling_mad_flag'].sum() > 0
    
    # Extreme returns should have high scores
    extreme_idx = sample_features['return_1h'].abs().nlargest(3).index
    assert result.loc[extreme_idx, 'rolling_mad_score'].mean() > 0.5
```

---

## 📁 FILE: tests/test_bollinger.py

**Purpose**: Unit tests for Bollinger detector.

```python
import pytest
import pandas as pd
import numpy as np
from src.detectors.bollinger import BollingerDetector
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    return config_reader.load_all()

@pytest.fixture
def sample_features():
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=500, freq='1h')
    
    # Generate price with trend
    price = 100 + np.cumsum(np.random.randn(500) * 0.5)
    
    # Add price spikes
    price[100] = price[99] * 1.10
    price[200] = price[199] * 0.90
    
    df = pd.DataFrame({'close': price}, index=dates)
    return df

def test_bollinger_computation(config, sample_features):
    """Test Bollinger Bands computation"""
    detector = BollingerDetector(config)
    
    middle, upper, lower, bandwidth = detector.compute_bollinger_bands(sample_features['close'])
    
    assert len(middle) == len(sample_features)
    assert all(upper >= middle)
    assert all(middle >= lower)

def test_detect(config, sample_features):
    """Test detection"""
    detector = BollingerDetector(config)
    result = detector.detect(sample_features)
    
    assert 'bollinger_score' in result.columns
    assert 'bollinger_flag' in result.columns
    assert 'bb_upper' in result.columns
    assert 'bb_lower' in result.columns

def test_breakout_detection(config, sample_features):
    """Test that price breakouts are detected"""
    detector = BollingerDetector(config)
    result = detector.detect(sample_features)
    
    # Should detect some breakouts
    assert result['bollinger_flag'].sum() > 0
```

---

## 📁 FILE: tests/test_cusum.py

**Purpose**: Unit tests for CUSUM detector.

```python
import pytest
import pandas as pd
import numpy as np
from src.detectors.cusum import CUSUMDetector
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    return config_reader.load_all()

@pytest.fixture
def sample_features_with_shift():
    """Create data with regime shift"""
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=500, freq='1h')
    
    # Create returns with regime shift
    returns = np.concatenate([
        np.random.randn(200) * 0.01,  # Normal regime
        np.random.randn(100) * 0.01 + 0.02,  # Upward shift
        np.random.randn(200) * 0.01  # Back to normal
    ])
    
    df = pd.DataFrame({'return_1h': returns}, index=dates)
    return df

def test_cusum_detection(config, sample_features_with_shift):
    """Test CUSUM change point detection"""
    detector = CUSUMDetector(config)
    
    pos, neg, flags = detector.cusum_detection(sample_features_with_shift['return_1h'])
    
    assert len(pos) == len(sample_features_with_shift)
    assert len(neg) == len(sample_features_with_shift)
    assert len(flags) == len(sample_features_with_shift)

def test_detect(config, sample_features_with_shift):
    """Test full detection"""
    detector = CUSUMDetector(config)
    result = detector.detect(sample_features_with_shift)
    
    assert 'cusum_score' in result.columns
    assert 'cusum_flag' in result.columns
    assert 'regime_shift_type' in result.columns

def test_regime_shift_detection(config, sample_features_with_shift):
    """Test that regime shifts are detected"""
    detector = CUSUMDetector(config)
    result = detector.detect(sample_features_with_shift)
    
    # Should detect the regime shift around index 200
    shift_region = result.iloc[180:220]
    assert shift_region['cusum_flag'].sum() > 0
```

---

## 📁 FILE: tests/test_score_fusion.py

**Purpose**: Unit tests for score fusion.

```python
import pytest
import pandas as pd
import numpy as np
from src.detectors.score_fusion import ScoreFusion
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    return config_reader.load_all()

@pytest.fixture
def sample_detector_results():
    """Create sample detector results"""
    dates = pd.date_range('2024-01-01', periods=100, freq='1h')
    
    results = {
        'isolation_forest': pd.DataFrame({
            'isolation_forest_score': np.random.rand(100),
            'isolation_forest_flag': np.random.randint(0, 2, 100)
        }, index=dates),
        'rolling_mad': pd.DataFrame({
            'rolling_mad_score': np.random.rand(100),
            'rolling_mad_flag': np.random.randint(0, 2, 100)
        }, index=dates),
        'bollinger': pd.DataFrame({
            'bollinger_score': np.random.rand(100),
            'bollinger_flag': np.random.randint(0, 2, 100)
        }, index=dates),
        'cusum': pd.DataFrame({
            'cusum_score': np.random.rand(100),
            'cusum_flag': np.random.randint(0, 2, 100)
        }, index=dates)
    }
    
    return results

def test_fusion_initialization(config):
    """Test fusion initialization"""
    fusion = ScoreFusion(config)
    
    assert fusion.weights is not None
    assert abs(sum(fusion.weights.values()) - 1.0) < 1e-6  # Weights sum to 1

def test_fuse_scores(config, sample_detector_results):
    """Test score fusion"""
    fusion = ScoreFusion(config)
    result = fusion.fuse_scores(sample_detector_results)
    
    assert 'composite_score' in result.columns
    assert 'composite_flag' in result.columns
    assert len(result) == 100

def test_composite_score_range(config, sample_detector_results):
    """Test composite scores are in valid range"""
    fusion = ScoreFusion(config)
    result = fusion.fuse_scores(sample_detector_results)
    
    assert all(0 <= s <= 1 for s in result['composite_score'])

def test_detector_agreement(config, sample_detector_results):
    """Test detector agreement analysis"""
    fusion = ScoreFusion(config)
    result = fusion.fuse_scores(sample_detector_results)
    
    agreement = fusion.get_detector_agreement(result)
    
    # Agreement matrix should be square
    assert agreement.shape[0] == agreement.shape[1]
    
    # Diagonal should be 1.0 (perfect agreement with self)
    assert all(agreement.iloc[i, i] == 1.0 for i in range(len(agreement)))
```

---

## 📁 FILE: tests/test_pipeline.py

**Purpose**: Integration tests for full pipeline.

```python
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from src.pipeline.full_pipeline import AnomalyDetectionPipeline
from src.pipeline.config_reader import config_reader

@pytest.fixture
def config():
    return config_reader.load_all()

@pytest.fixture
def setup_test_data(tmp_path):
    """Create test data files"""
    # Create directories
    (tmp_path / "data" / "features").mkdir(parents=True, exist_ok=True)
    
    # Generate sample features
    np.random.seed(42)
    dates = pd.date_range('2024-01-01', periods=500, freq='1h')
    
    features = pd.DataFrame({
        'close': 100 + np.cumsum(np.random.randn(500) * 0.5),
        'high': 101 + np.cumsum(np.random.randn(500) * 0.5),
        'low': 99 + np.cumsum(np.random.randn(500) * 0.5),
        'volume': np.random.randint(1000, 10000, 500),
        'return_1h': np.random.randn(500) * 0.02,
        'return_4h': np.random.randn(500) * 0.04,
        'volatility': np.abs(np.random.randn(500) * 0.01),
        'volume_zscore': np.random.randn(500),
        'volume_ma': np.random.randint(5000, 8000, 500),
        'mad_zscore': np.abs(np.random.randn(500)),
        'bb_zscore': np.random.randn(500),
        'bb_position': np.random.rand(500),
        'roc_12h': np.random.randn(500) * 2,
        'spread_proxy': np.random.rand(500) * 0.01,
        'illiquidity': np.random.rand(500) * 0.0001,
        'illiquidity_ma': np.random.rand(500) * 0.0001
    }, index=dates)
    
    # Save test features
    features.to_csv(tmp_path / "data" / "features" / "TEST_features.csv")
    
    return tmp_path

def test_pipeline_initialization(config):
    """Test pipeline can be initialized"""
    pipeline = AnomalyDetectionPipeline(config)
    assert pipeline is not None

def test_pipeline_summary_generation(config, setup_test_data, monkeypatch):
    """Test summary generation"""
    # Change working directory for this test
    monkeypatch.chdir(setup_test_data)
    
    pipeline = AnomalyDetectionPipeline(config)
    
    # Create dummy results
    dates = pd.date_range('2024-01-01', periods=100, freq='1h')
    results = pd.DataFrame({
        'composite_score': np.random.rand(100),
        'composite_flag': np.random.randint(0, 2, 100),
        'classification': ['normal'] * 80 + ['volatility_spike'] * 10 + 
                         ['volume_anomaly'] * 5 + ['mixed'] * 5
    }, index=dates)
    
    features = pd.DataFrame({
        'close': 100 + np.cumsum(np.random.randn(100))
    }, index=dates)
    
    # Generate summary
    pipeline.generate_summary('TEST', results, features)
    
    # Check summary file was created
    summary_file = setup_test_data / "reports" / "anomalies" / "TEST_summary.txt"
    assert summary_file.exists()

@pytest.mark.slow
def test_full_pipeline_run(config, setup_test_data, monkeypatch):
    """Test full pipeline execution (slow test)"""
    monkeypatch.chdir(setup_test_data)
    
    pipeline = AnomalyDetectionPipeline(config)
    
    # Run pipeline
    result = pipeline.run_symbol('TEST', 'crypto')
    
    # Check outputs
    assert result is not None
    assert 'composite_score' in result.columns
    assert 'classification' in result.columns
```

---

## 📦 PROJECT STRUCTURE SUMMARY

```
crypto-fx-anomaly-detection/
├── README.md                          # Project documentation
├── requirements.txt                   # Dependencies
├── config/
│   ├── params.yaml                    # Algorithm parameters
│   ├── symbols.yaml                   # Asset definitions
│   └── thresholds.yaml                # Detection thresholds
├── data/
│   ├── raw/                          # Raw market data
│   ├── processed/                    # Cleaned data
│   └── features/                     # Feature sets
├── src/
│   ├── data/
│   │   ├── fetch_data.py            # Data fetching
│   │   ├── preprocess.py            # Data cleaning
│   │   └── loaders.py               # Data loading utilities
│   ├── features/
│   │   └── build_features.py        # Feature engineering
│   ├── detectors/
│   │   ├── isolation_forest.py      # Isolation Forest detector
│   │   ├── rolling_mad.py           # Rolling MAD detector
│   │   ├── bollinger.py             # Bollinger Bands detector
│   │   ├── cusum.py                 # CUSUM detector
│   │   └── score_fusion.py          # Score fusion
│   ├── classification/
│   │   └── classifier.py            # Anomaly classifier
│   ├── visualization/
│   │   └── plots.py                 # Visualization suite
│   ├── pipeline/
│   │   ├── full_pipeline.py         # Pipeline orchestration
│   │   ├── config_reader.py         # Configuration loader
│   │   └── run_all.py               # Main entry point
│   └── utils/
│       ├── logger.py                # Logging utilities
│       ├── scaling.py               # Feature scaling
│       └── time_utils.py            # Time utilities
└── tests/
    ├── test_isolation_forest.py     # IF tests
    ├── test_rolling_mad.py          # MAD tests
    ├── test_bollinger.py            # Bollinger tests
    ├── test_cusum.py                # CUSUM tests
    ├── test_score_fusion.py         # Fusion tests
    └── test_pipeline.py             # Integration tests
```

---

## 🚀 HOW TO RUN THE PROJECT

### 1. Installation

```bash
# Clone or create project directory
mkdir crypto-fx-anomaly-detection
cd crypto-fx-anomaly-detection

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Edit configuration files in `config/`:

- **params.yaml**: Adjust detection parameters (windows, thresholds)
- **symbols.yaml**: Add/remove symbols to analyze
- **thresholds.yaml**: Customize anomaly thresholds

### 3. Run Complete Pipeline

```bash
# Run everything (fetch → process → detect → visualize)
python src/pipeline/run_all.py
```

### 4. Run Individual Components

```bash
# Fetch data only
python src/data/fetch_data.py

# Preprocess data
python src/data/preprocess.py

# Build features
python src/features/build_features.py

# Run single detector
python src/detectors/isolation_forest.py
```

### 5. Run Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test
pytest tests/test_isolation_forest.py -v
```

### 6. View Results

Results are saved in:
- `reports/anomalies/`: CSV files with detection results
- `reports/plots/`: Visualization PNG files
- `reports/cross_symbol_summary.txt`: Comparative analysis

---

## 📊 OUTPUT FILES

### For Each Symbol

1. **{SYMBOL}_anomalies.csv**: Complete detection results
2. **{SYMBOL}_timeline.png**: Anomaly timeline chart
3. **{SYMBOL}_heatmap.png**: Intensity heatmap
4. **{SYMBOL}_comprehensive.png**: Price-volume-volatility analysis
5. **{SYMBOL}_detector_comparison.png**: Detector performance
6. **{SYMBOL}_summary.txt**: Text summary report

### Cross-Symbol

- **cross_symbol_summary.txt**: Comparative analysis across all assets

---

## 🔧 CUSTOMIZATION

### Add New Detector

1. Create `src/detectors/my_detector.py`
2. Implement with same interface (detect method returning score + flag)
3. Add to `full_pipeline.py`
4. Update fusion weights in `params.yaml`

### Add New Asset

Edit `config/symbols.yaml`:

```yaml
- symbol: "SOL"
  name: "Solana"
  type: "crypto"
  ticker: "SOL-USD"
  data_source: "yfinance"
```

### Adjust Sensitivity

Edit `config/params.yaml`:

```yaml
fusion:
  composite_threshold: 0.70  # Increase for fewer detections
```

---

## 📝 KEY DESIGN PRINCIPLES

1. **Separation of Concerns**: Each module has single responsibility
2. **Consistent Interfaces**: All detectors return (score, flag) tuples
3. **Configuration-Driven**: All parameters in YAML files
4. **Pipeline-Oriented**: Clear data flow through stages
5. **Reproducible**: Random seeds and deterministic operations
6. **Testable**: Unit tests for all components
7. **Production-Ready**: Error handling, logging, documentation

---

## 🎯 SYSTEM FLOW

```
Raw Data → Preprocessing → Feature Engineering → Detection
    ↓          ↓                ↓                  ↓
  CSV       Cleaned         Features         4 Detectors
  Files     OHLCV          (20+ cols)        (IF/MAD/BB/CUSUM)
                                                  ↓
                                            Score Fusion
                                                  ↓
                                          Classification
                                                  ↓
                                          Visualization
                                                  ↓
                                         Reports & Plots
```

This is a complete, production-ready system ready for immediate deployment!
    logger.info("CRYPTO-FX ANOMALY DETECTION SYSTEM")
    logger.info("="*80)
    
    # Load configuration
    logger.info("Loading configuration...")
    config = config_reader.load_all()
    symbols = config['symbols']['symbols']
    
    logger.info(f"Configured symbols: {[s['symbol'] for s in symbols]}")
    
    # Step 1: Fetch data
    logger.info("\n" + "="*80)
    logger.info("STEP 1: FETCHING DATA")
    logger.info("="*80)
    fetcher = DataFetcher(config)
    fetcher.fetch_all()
    
    # Step 2: Preprocess data
    logger.info("\n" + "="*80)
    logger.info("STEP 2: PREPROCESSING DATA")
    logger.info("="*80)
    preprocessor = DataPreprocessor()
    preprocessor.process_all()
    
    # Step 3: Build features
    logger.info("\n" + "="*80)
    logger.info("STEP 3: BUILDING FEATURES")
    logger.info("="*80)
    feature_builder = FeatureBuilder(config)
    feature_builder.build_all()
    
    # Step 4: Run anomaly detection pipeline
    logger.info("\n" + "="*80)
    logger.info("STEP 4: RUNNING ANOMALY DETECTION")
    logger.info("="*80)
    pipeline = AnomalyDetectionPipeline(config)
    
    results = {}
    for symbol_config in symbols:
        symbol = symbol_config['symbol']
        asset_type = symbol_config['type']
        
        try:
            result = pipeline.run_symbol(symbol, asset_type)
            results[symbol] = result
            logger.info(f"✓ {symbol} processed successfully")
        except Exception as e:
            logger.error(f"✗ {symbol} failed: {e}")
            continue
    
    # Generate cross-symbol summary
    logger.info("\n" + "="*80)
    logger.info("GENERATING CROSS-SYMBOL SUMMARY")
    logger.info("="*80)
    generate_cross_symbol_summary(results, config)
    
    # Finish
    elapsed = time.time() - start_time
    logger.info("\n" + "="*80)
    logger.info(f"PIPELINE COMPLETE")
    logger.info(f"Total execution time: {elapsed/60:.2f} minutes")
    logger.info(f"Processed {len(results)} symbols")
    logger.info("="*80)