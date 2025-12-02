"""
Linguistic feature extraction for speech analysis
Supports both English and Vietnamese

Features:
- Speech rate (syllables/second, words/minute)
- Articulation rate (excluding pauses)
- Phoneme duration statistics
- Voice quality metrics
"""

import numpy as np
import librosa
from typing import Dict, Optional, Tuple
import re

class LinguisticFeatureExtractor:
    """
    Extract linguistic features from speech
    Supports English and Vietnamese
    """
    
    def __init__(self, language: str = 'auto'):
        """
        Args:
            language: 'en' (English), 'vi' (Vietnamese), or 'auto' (detect)
        """
        self.language = language
        
        # Syllable patterns for language detection
        self.patterns = {
            'en': r'[aeiouAEIOU]+',  # Vowel clusters
            'vi': r'[aăâeêioôơuưyAĂÂEÊIOÔƠUƯY]+'  # Vietnamese vowels
        }
        
        # Average syllable durations (seconds)
        self.avg_syllable_duration = {
            'en': 0.2,  # English: ~200ms per syllable
            'vi': 0.15  # Vietnamese: ~150ms per syllable (faster)
        }
        
        # Phoneme sets for articulation analysis
        self.phoneme_categories = {
            'en': {
                'vowels': set('aeiouAEIOU'),
                'consonants': set('bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ'),
                'plosives': set('pbtdkgPBTDKG'),
                'fricatives': set('fvszFVSZ'),
                'nasals': set('mnMN'),
                'liquids': set('lrLR')
            },
            'vi': {
                'vowels': set('aăâeêioôơuưyAĂÂEÊIOÔƠUƯY'),
                'consonants': set('bcdđghklmnpqrstvxBCDĐGHKLMNPQRSTVX'),
                'tones': ['ngang', 'huyền', 'sắc', 'hỏi', 'ngã', 'nặng']
            }
        }
    
    def detect_language(self, text: Optional[str] = None) -> str:
        """
        Auto-detect language from text or use default
        
        Args:
            text: Optional text transcript
        
        Returns:
            'en' or 'vi'
        """
        if self.language in ['en', 'vi']:
            return self.language
        
        if text:
            # Count Vietnamese-specific characters
            vi_chars = len(re.findall(r'[ăâêôơưđĂÂÊÔƠƯĐ]', text))
            
            if vi_chars > 0:
                return 'vi'
            else:
                return 'en'
        
        # Default to English if no text
        return 'en'
    
    def estimate_syllable_count(
        self,
        audio: np.ndarray,
        sr: int,
        language: Optional[str] = None
    ) -> int:
        """
        Estimate syllable count from audio using energy peaks
        
        Args:
            audio: Audio signal
            sr: Sample rate
            language: Language code
        
        Returns:
            Estimated syllable count
        """
        if language is None:
            language = self.language
        
        # Calculate energy envelope
        hop_length = 512
        energy = librosa.feature.rms(
            y=audio,
            frame_length=2048,
            hop_length=hop_length
        )[0]
        
        # Normalize energy
        energy_norm = (energy - np.min(energy)) / (np.max(energy) - np.min(energy) + 1e-10)
        
        # Dynamic threshold based on energy distribution
        threshold = np.percentile(energy_norm, 60)
        
        # Find peaks (syllable nuclei)
        from scipy.signal import find_peaks
        
        # Minimum distance between syllables
        min_syllable_duration = self.avg_syllable_duration[language] * 0.5
        min_distance = int(min_syllable_duration * sr / hop_length)
        
        peaks, _ = find_peaks(
            energy_norm,
            height=threshold,
            distance=min_distance
        )
        
        return len(peaks)
    
    def calculate_speech_rate(
        self,
        audio: np.ndarray,
        sr: int,
        language: Optional[str] = None,
        transcript: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Calculate speech rate metrics
        
        Args:
            audio: Audio signal
            sr: Sample rate
            language: Language code
            transcript: Optional text transcript for word count
        
        Returns:
            Dictionary with speech rate metrics
        """
        if language is None:
            language = self.detect_language(transcript)
        
        # Total duration
        total_duration = len(audio) / sr
        
        # Estimate syllable count
        syllable_count = self.estimate_syllable_count(audio, sr, language)
        
        # Syllables per second
        syllables_per_second = syllable_count / total_duration if total_duration > 0 else 0
        
        # Estimate word count
        if transcript:
            word_count = len(transcript.split())
        else:
            # Estimate: English ~1.5 syllables/word, Vietnamese ~1.2 syllables/word
            syllables_per_word = 1.5 if language == 'en' else 1.2
            word_count = syllable_count / syllables_per_word
        
        # Words per minute
        words_per_minute = (word_count / total_duration) * 60 if total_duration > 0 else 0
        
        return {
            'syllable_count': syllable_count,
            'word_count_estimated': word_count,
            'total_duration': total_duration,
            'syllables_per_second': syllables_per_second,
            'words_per_minute': words_per_minute,
            'language': language
        }
    
    def calculate_articulation_rate(
        self,
        audio: np.ndarray,
        sr: int,
        language: Optional[str] = None,
        transcript: Optional[str] = None,
        silence_threshold_db: float = -40
    ) -> Dict[str, float]:
        """
        Calculate articulation rate (excluding pauses)
        
        Args:
            audio: Audio signal
            sr: Sample rate
            language: Language code
            transcript: Optional text transcript
            silence_threshold_db: Silence threshold in dB
        
        Returns:
            Dictionary with articulation rate metrics
        """
        if language is None:
            language = self.detect_language(transcript)
        
        # Detect non-silent segments
        intervals = librosa.effects.split(
            audio,
            top_db=-silence_threshold_db
        )
        
        # Calculate speech duration (excluding pauses)
        speech_duration = sum((end - start) / sr for start, end in intervals)
        
        if speech_duration == 0:
            return {
                'articulation_rate_sps': 0.0,
                'articulation_rate_wpm': 0.0,
                'speech_duration': 0.0,
                'pause_duration': 0.0,
                'speech_ratio': 0.0
            }
        
        # Estimate syllables in speech segments
        syllable_count = 0
        for start, end in intervals:
            segment = audio[start:end]
            syllable_count += self.estimate_syllable_count(segment, sr, language)
        
        # Articulation rate (syllables per second of actual speech)
        articulation_rate_sps = syllable_count / speech_duration
        
        # Estimate words
        syllables_per_word = 1.5 if language == 'en' else 1.2
        word_count = syllable_count / syllables_per_word
        
        # Articulation rate in words per minute
        articulation_rate_wpm = (word_count / speech_duration) * 60
        
        # Pause statistics
        total_duration = len(audio) / sr
        pause_duration = total_duration - speech_duration
        speech_ratio = speech_duration / total_duration if total_duration > 0 else 0
        
        return {
            'articulation_rate_sps': articulation_rate_sps,
            'articulation_rate_wpm': articulation_rate_wpm,
            'speech_duration': speech_duration,
            'pause_duration': pause_duration,
            'speech_ratio': speech_ratio,
            'num_speech_segments': len(intervals),
            'language': language
        }
    
    def analyze_phoneme_durations(
        self,
        audio: np.ndarray,
        sr: int,
        language: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Analyze phoneme duration patterns
        Uses energy-based segmentation as proxy for phoneme boundaries
        
        Args:
            audio: Audio signal
            sr: Sample rate
            language: Language code
        
        Returns:
            Dictionary with phoneme duration statistics
        """
        if language is None:
            language = self.language if self.language != 'auto' else 'en'
        
        # Extract segments
        intervals = librosa.effects.split(audio, top_db=-40)
        
        if len(intervals) == 0:
            return {
                'avg_segment_duration': 0.0,
                'std_segment_duration': 0.0,
                'min_segment_duration': 0.0,
                'max_segment_duration': 0.0,
                'segment_duration_cv': 0.0  # Coefficient of variation
            }
        
        # Calculate segment durations
        durations = [(end - start) / sr for start, end in intervals]
        
        avg_duration = np.mean(durations)
        std_duration = np.std(durations)
        
        # Coefficient of variation (normalized std)
        cv = std_duration / avg_duration if avg_duration > 0 else 0
        
        return {
            'avg_segment_duration': avg_duration,
            'std_segment_duration': std_duration,
            'min_segment_duration': np.min(durations),
            'max_segment_duration': np.max(durations),
            'segment_duration_cv': cv,
            'num_segments': len(durations)
        }
    
    def analyze_voice_quality(
        self,
        audio: np.ndarray,
        sr: int
    ) -> Dict[str, float]:
        """
        Analyze voice quality metrics
        
        Args:
            audio: Audio signal
            sr: Sample rate
        
        Returns:
            Dictionary with voice quality metrics
        """
        # Jitter (pitch perturbation)
        # Estimate using autocorrelation
        autocorr = librosa.autocorrelate(audio)
        
        # Find fundamental period from autocorrelation peak
        peaks = np.where(autocorr[1:] > 0.7 * np.max(autocorr))[0] + 1
        
        if len(peaks) > 1:
            # Calculate period variations (jitter proxy)
            period_diffs = np.diff(peaks)
            jitter = np.std(period_diffs) / np.mean(period_diffs) if np.mean(period_diffs) > 0 else 0
        else:
            jitter = 0.0
        
        # Shimmer (amplitude perturbation)
        # Calculate local amplitude variations
        frame_length = 2048
        hop_length = 512
        
        rms = librosa.feature.rms(
            y=audio,
            frame_length=frame_length,
            hop_length=hop_length
        )[0]
        
        if len(rms) > 1:
            rms_diffs = np.abs(np.diff(rms))
            shimmer = np.mean(rms_diffs) / np.mean(rms) if np.mean(rms) > 0 else 0
        else:
            shimmer = 0.0
        
        # Harmonics-to-Noise Ratio (HNR) approximation
        # Using spectral flatness as proxy
        spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=audio))
        
        # Convert to HNR-like scale
        hnr = -10 * np.log10(spectral_flatness + 1e-10)
        
        return {
            'jitter': float(jitter),
            'shimmer': float(shimmer),
            'hnr': float(hnr),
            'spectral_flatness': float(spectral_flatness)
        }
    
    def extract_all(
        self,
        audio: np.ndarray,
        sr: int,
        transcript: Optional[str] = None,
        language: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Extract all linguistic features
        
        Args:
            audio: Audio signal
            sr: Sample rate
            transcript: Optional text transcript
            language: Language code ('en', 'vi', or 'auto')
        
        Returns:
            Dictionary with all linguistic features
        """
        # Detect language
        detected_language = self.detect_language(transcript) if language is None else language
        
        # Speech rate
        speech_rate = self.calculate_speech_rate(audio, sr, detected_language, transcript)
        
        # Articulation rate
        articulation_rate = self.calculate_articulation_rate(
            audio, sr, detected_language, transcript
        )
        
        # Phoneme durations
        phoneme_durations = self.analyze_phoneme_durations(audio, sr, detected_language)
        
        # Voice quality
        voice_quality = self.analyze_voice_quality(audio, sr)
        
        # Combine all features
        all_features = {}
        all_features.update(speech_rate)
        all_features.update(articulation_rate)
        all_features.update(phoneme_durations)
        all_features.update(voice_quality)
        
        return all_features
