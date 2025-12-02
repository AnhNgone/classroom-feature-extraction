"""Pause and silence statistics extraction"""
import numpy as np
import librosa
from typing import Dict

class PauseFeatureExtractor:
    """Extract pause-related features"""
    
    def __init__(self, config):
        self.config = config
    
    def extract_pause_stats(
        self,
        audio: np.ndarray,
        sr: int,
        top_db: int = 30
    ) -> Dict[str, float]:
        """
        Extract pause statistics from audio
        
        Returns:
            Dictionary with pause-related features
        """
        # Simple VAD using energy threshold
        intervals = librosa.effects.split(audio, top_db=top_db)
        
        if len(intervals) == 0:
            return {
                'num_pauses': 0,
                'total_pause_duration': 0.0,
                'avg_pause_duration': 0.0,
                'max_pause_duration': 0.0,
                'pause_rate': 0.0,
                'speech_rate': 0.0
            }
        
        # Calculate pause durations
        pause_durations = []
        for i in range(len(intervals) - 1):
            pause_start = intervals[i][1]
            pause_end = intervals[i + 1][0]
            pause_duration = (pause_end - pause_start) / sr
            pause_durations.append(pause_duration)
        
        # Speech durations
        speech_durations = [(end - start) / sr for start, end in intervals]
        
        # Calculate features
        total_duration = len(audio) / sr
        total_pause = sum(pause_durations)
        total_speech = sum(speech_durations)
        
        features = {
            'num_pauses': len(pause_durations),
            'total_pause_duration': total_pause,
            'avg_pause_duration': np.mean(pause_durations) if pause_durations else 0.0,
            'max_pause_duration': max(pause_durations) if pause_durations else 0.0,
            'pause_rate': len(pause_durations) / total_duration if total_duration > 0 else 0.0,
            'speech_rate': total_speech / total_duration if total_duration > 0 else 0.0
        }
        
        return features