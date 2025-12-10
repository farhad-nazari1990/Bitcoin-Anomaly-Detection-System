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