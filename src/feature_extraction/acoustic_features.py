"""Acoustic feature extraction (MFCC, mel-spectrogram, spectral)"""
import numpy as np
import librosa
from typing import Dict, Optional

class AcousticFeatureExtractor:
    """Extract acoustic features from audio"""
    
    def __init__(self, config):
        """
        Args:
            config: Config object with feature extraction parameters
        """
        self.config = config
    
    def extract_mfcc(
        self,
        audio: np.ndarray,
        sr: int
    ) -> Dict[str, np.ndarray]:
        """
        Extract MFCC features
        
        Returns:
            Dictionary with mfcc, delta, delta_delta
        """
        n_mfcc = self.config.get('features.mfcc.n_mfcc', 13)
        n_fft = self.config.get('features.mfcc.n_fft', 2048)
        hop_length = self.config.get('features.mfcc.hop_length', 512)
        
        # Extract MFCC
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=n_mfcc,
            n_fft=n_fft,
            hop_length=hop_length
        )
        
        features = {'mfcc': mfcc}
        
        # Delta features (velocity)
        if self.config.get('features.mfcc.delta', True):
            delta = librosa.feature.delta(mfcc)
            features['mfcc_delta'] = delta
        
        # Delta-delta features (acceleration)
        if self.config.get('features.mfcc.delta_delta', True):
            delta_delta = librosa.feature.delta(mfcc, order=2)
            features['mfcc_delta_delta'] = delta_delta
        
        return features
    
    def extract_mel_spectrogram(
        self,
        audio: np.ndarray,
        sr: int
    ) -> np.ndarray:
        """Extract mel-spectrogram"""
        n_fft = self.config.get('features.mel_spectrogram.n_fft', 2048)
        hop_length = self.config.get('features.mel_spectrogram.hop_length', 512)
        n_mels = self.config.get('features.mel_spectrogram.n_mels', 128)
        
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
        
        # Convert to dB scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db
    
    def extract_spectral_features(
        self,
        audio: np.ndarray,
        sr: int
    ) -> Dict[str, np.ndarray]:
        """Extract spectral features"""
        features = {}
        
        feature_list = self.config.get('features.spectral.features', [])
        
        if 'spectral_centroid' in feature_list:
            features['spectral_centroid'] = librosa.feature.spectral_centroid(
                y=audio, sr=sr
            )[0]
        
        if 'spectral_bandwidth' in feature_list:
            features['spectral_bandwidth'] = librosa.feature.spectral_bandwidth(
                y=audio, sr=sr
            )[0]
        
        if 'spectral_rolloff' in feature_list:
            features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
                y=audio, sr=sr
            )[0]
        
        if 'spectral_contrast' in feature_list:
            features['spectral_contrast'] = librosa.feature.spectral_contrast(
                y=audio, sr=sr
            )
        
        if 'zero_crossing_rate' in feature_list:
            features['zero_crossing_rate'] = librosa.feature.zero_crossing_rate(
                audio
            )[0]
        
        return features
    
    def extract_all(
        self,
        audio: np.ndarray,
        sr: int
    ) -> Dict[str, np.ndarray]:
        """Extract all configured acoustic features"""
        all_features = {}
        
        # MFCC
        if self.config.get('features.mfcc.enabled', True):
            mfcc_features = self.extract_mfcc(audio, sr)
            all_features.update(mfcc_features)
        
        # Mel spectrogram
        if self.config.get('features.mel_spectrogram.enabled', True):
            all_features['mel_spectrogram'] = self.extract_mel_spectrogram(audio, sr)
        
        # Spectral features
        if self.config.get('features.spectral.enabled', True):
            spectral_features = self.extract_spectral_features(audio, sr)
            all_features.update(spectral_features)
        
        return all_features