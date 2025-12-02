"""Aggregate time-series features into statistical summaries"""
import numpy as np
from typing import Dict, List

class FeatureAggregator:
    """Aggregate features using statistical functions"""
    
    def __init__(self, methods: List[str] = None):
        """
        Args:
            methods: List of aggregation methods
                    ['mean', 'std', 'min', 'max', 'median', 'q25', 'q75']
        """
        if methods is None:
            methods = ['mean', 'std', 'min', 'max']
        
        self.methods = methods
    
    def aggregate(
        self,
        features: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Aggregate time-series features
        
        Args:
            features: Dictionary of time-series features
        
        Returns:
            Dictionary of aggregated features
        """
        aggregated = {}
        
        for feature_name, feature_data in features.items():
            # Skip if already scalar
            if isinstance(feature_data, (int, float)):
                aggregated[feature_name] = float(feature_data)
                continue
            
            # Handle NaN values
            feature_data = np.array(feature_data)
            feature_data = feature_data[~np.isnan(feature_data)]
            
            if len(feature_data) == 0:
                continue
            
            # Multi-dimensional features (e.g., MFCC)
            if feature_data.ndim > 1:
                # Aggregate each dimension separately
                for i in range(feature_data.shape[0]):
                    dim_data = feature_data[i, :]
                    dim_data = dim_data[~np.isnan(dim_data)]
                    
                    if len(dim_data) > 0:
                        agg_features = self._compute_statistics(dim_data)
                        for method, value in agg_features.items():
                            aggregated[f"{feature_name}_{i}_{method}"] = value
            else:
                # 1D features
                agg_features = self._compute_statistics(feature_data)
                for method, value in agg_features.items():
                    aggregated[f"{feature_name}_{method}"] = value
        
        return aggregated
    
    def _compute_statistics(self, data: np.ndarray) -> Dict[str, float]:
        """Compute statistical aggregations"""
        stats = {}
        
        if 'mean' in self.methods:
            stats['mean'] = float(np.mean(data))
        
        if 'std' in self.methods:
            stats['std'] = float(np.std(data))
        
        if 'min' in self.methods:
            stats['min'] = float(np.min(data))
        
        if 'max' in self.methods:
            stats['max'] = float(np.max(data))
        
        if 'median' in self.methods:
            stats['median'] = float(np.median(data))
        
        if 'q25' in self.methods:
            stats['q25'] = float(np.percentile(data, 25))
        
        if 'q75' in self.methods:
            stats['q75'] = float(np.percentile(data, 75))
        
        return stats
