"""Prosodic feature extraction (pitch, energy, rhythm)"""
import numpy as np
import librosa
from typing import Dict

class ProsodicFeatureExtractor:
    """Extract prosodic features from audio"""
    
    def __init__(self, config):
        """
        Args:
            config: Config object with feature extraction parameters
        """
        self.config = config
    
    def extract_pitch(
        self,
        audio: np.ndarray,
        sr: int
    ) -> Dict[str, np.ndarray]:
        """
        Extract pitch (F0) features
        
        Returns:
            Dictionary with pitch and pitch_confidence
        """
        method = self.config.get('features.prosodic.pitch.method', 'pyin')
        fmin = self.config.get('features.prosodic.pitch.fmin', 75)
        fmax = self.config.get('features.prosodic.pitch.fmax', 600)
        
        if method == 'pyin':
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio,
                fmin=fmin,
                fmax=fmax,
                sr=sr
            )
            
            return {
                'pitch': f0,
                'pitch_confidence': voiced_probs
            }
        
        elif method == 'yin':
            f0 = librosa.yin(
                audio,
                fmin=fmin,
                fmax=fmax,
                sr=sr
            )
            
            return {'pitch': f0}
        
        else:
            raise ValueError(f"Unknown pitch method: {method}")
    
    def extract_energy(
        self,
        audio: np.ndarray,
        sr: int
    ) -> Dict[str, np.ndarray]:
        """Extract energy features"""
        method = self.config.get('features.prosodic.energy.method', 'rms')
        frame_length = self.config.get('features.prosodic.energy.frame_length', 2048)
        hop_length = self.config.get('features.prosodic.energy.hop_length', 512)
        
        if method == 'rms':
            # RMS energy
            rms = librosa.feature.rms(
                y=audio,
                frame_length=frame_length,
                hop_length=hop_length
            )[0]
            
            return {'rms_energy': rms}
        
        else:
            raise ValueError(f"Unknown energy method: {method}")
    
    def extract_rhythm(
        self,
        audio: np.ndarray,
        sr: int
    ) -> Dict[str, float]:
        """Extract rhythm features"""
        features = {}
        
        # Tempo
        if self.config.get('features.prosodic.rhythm.tempo', True):
            tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
            features['tempo'] = float(tempo)
        
        return features
    
    def extract_all(
        self,
        audio: np.ndarray,
        sr: int
    ) -> Dict:
        """Extract all prosodic features"""
        all_features = {}
        
        if not self.config.get('features.prosodic.enabled', True):
            return all_features
        
        # Pitch
        try:
            pitch_features = self.extract_pitch(audio, sr)
            all_features.update(pitch_features)
        except Exception as e:
            print(f"Warning: Pitch extraction failed: {str(e)}")
        
        # Energy
        energy_features = self.extract_energy(audio, sr)
        all_features.update(energy_features)
        
        # Rhythm
        rhythm_features = self.extract_rhythm(audio, sr)
        all_features.update(rhythm_features)
        
        return all_features
