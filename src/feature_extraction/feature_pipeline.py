"""
Complete feature extraction pipeline WITH linguistic features
Supports English and Vietnamese
"""
import numpy as np
from pathlib import Path
from typing import Dict, Optional
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.audio_io import AudioIO
from src.utils.logger import setup_logger
from .acoustic_features import AcousticFeatureExtractor
from .prosodic_features import ProsodicFeatureExtractor
from .pause_features import PauseFeatureExtractor
from .linguistic_features import LinguisticFeatureExtractor  # NEW!
from .feature_aggregator import FeatureAggregator

class FeatureExtractionPipeline:
    """
    Complete pipeline for feature extraction
    NOW WITH LINGUISTIC FEATURES (speech rate, articulation, voice quality)
    """
    
    def __init__(self, config):
        """
        Args:
            config: Config object with feature extraction parameters
        """
        self.config = config
        self.logger = setup_logger('feature_extraction')
        
        # Initialize extractors
        self.acoustic = AcousticFeatureExtractor(config)
        self.prosodic = ProsodicFeatureExtractor(config)
        self.pause = PauseFeatureExtractor(config)
        
        # NEW: Linguistic feature extractor
        self.linguistic = LinguisticFeatureExtractor(
            language=config.get('features.linguistic.language', 'auto')
        )
        
        # Initialize aggregator
        agg_methods = config.get('features.statistics.methods', 
                                 ['mean', 'std', 'min', 'max'])
        self.aggregator = FeatureAggregator(methods=agg_methods)
    
    def extract(
        self,
        audio_path: str,
        output_path: str = None,
        transcript: Optional[str] = None,
        language: Optional[str] = None
    ) -> Dict:
        """
        Extract all features from audio file
        
        Args:
            audio_path: Input audio file
            output_path: Output path for features (optional)
            transcript: Optional text transcript for linguistic analysis
            language: Optional language code ('en', 'vi', or 'auto')
        
        Returns:
            Dictionary with raw and aggregated features
        """
        self.logger.info("=" * 80)
        self.logger.info(f"Extracting features: {audio_path}")
        self.logger.info("=" * 80)
        
        # Load audio
        self.logger.info("[1/5] Loading audio...")
        audio, sr = AudioIO.load(audio_path)
        duration = len(audio) / sr
        self.logger.info(f"  Duration: {duration:.2f}s @ {sr}Hz")
        
        # Extract acoustic features
        self.logger.info("[2/5] Extracting acoustic features...")
        acoustic_features = self.acoustic.extract_all(audio, sr)
        self.logger.info(f"  Extracted {len(acoustic_features)} acoustic features")
        
        # Extract prosodic features
        self.logger.info("[3/5] Extracting prosodic features...")
        prosodic_features = self.prosodic.extract_all(audio, sr)
        self.logger.info(f"  Extracted {len(prosodic_features)} prosodic features")
        
        # Extract linguistic features (NEW!)
        self.logger.info("[4/5] Extracting linguistic features...")
        if self.config.get('features.linguistic.enabled', True):
            linguistic_features = self.linguistic.extract_all(
                audio, sr, transcript, language
            )
            self.logger.info(
                f"  Extracted {len(linguistic_features)} linguistic features "
                f"(Language: {linguistic_features.get('language', 'unknown')})"
            )
        else:
            linguistic_features = {}
            self.logger.info("  Linguistic features disabled")
        
        # Extract pause features
        self.logger.info("[5/5] Extracting pause features...")
        if self.config.get('features.pause_features.enabled', True):
            pause_features = self.pause.extract_pause_stats(audio, sr)
            self.logger.info(f"  Extracted {len(pause_features)} pause features")
        else:
            pause_features = {}
        
        # Combine all time-series features
        raw_features = {}
        raw_features.update(acoustic_features)
        raw_features.update(prosodic_features)
        
        # Aggregate time-series features
        self.logger.info("Aggregating features...")
        aggregated_features = self.aggregator.aggregate(raw_features)
        
        # Add scalar features (already aggregated)
        aggregated_features.update(pause_features)
        aggregated_features.update(linguistic_features)  # NEW!
        
        self.logger.info(f"  Total aggregated features: {len(aggregated_features)}")
        
        # Save if output path specified
        if output_path:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Save raw features if configured
            if self.config.get('output.save_raw_features', False):
                raw_file = output_file.parent / f"{output_file.stem}_raw.npy"
                np.save(raw_file, raw_features)
                self.logger.info(f"  Saved raw features: {raw_file}")
            
            # Save aggregated features
            if self.config.get('output.save_aggregated', True):
                np.save(output_file, aggregated_features)
                self.logger.info(f"  Saved aggregated: {output_file}")
        
        self.logger.info("=" * 80)
        self.logger.info("✓ Feature extraction complete")
        self.logger.info("=" * 80)
        
        return {
            'raw_features': raw_features,
            'aggregated_features': aggregated_features,
            'output_path': output_path
        }
    
    def extract_batch(
        self,
        input_dir: str,
        output_dir: str,
        pattern: str = "*.wav",
        transcript_file: Optional[str] = None
    ):
        """
        Extract features from all audio files in directory
        
        Args:
            input_dir: Input directory
            output_dir: Output directory
            pattern: File pattern to match
            transcript_file: Optional CSV file with transcripts
                           Format: filename,transcript,language
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Load transcripts if provided
        transcripts = {}
        languages = {}
        if transcript_file:
            import csv
            with open(transcript_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    filename = row['filename']
                    transcripts[filename] = row.get('transcript', '')
                    languages[filename] = row.get('language', 'auto')
            self.logger.info(f"Loaded {len(transcripts)} transcripts from {transcript_file}")
        
        # Find audio files
        audio_files = list(input_path.glob(pattern))
        self.logger.info(f"Found {len(audio_files)} files to process")
        
        results = []
        for i, audio_file in enumerate(audio_files, 1):
            self.logger.info(f"\n[{i}/{len(audio_files)}] {audio_file.name}")
            
            output_file = output_path / f"{audio_file.stem}_features.npy"
            
            # Get transcript and language if available
            transcript = transcripts.get(audio_file.name, None)
            language = languages.get(audio_file.name, None)
            
            try:
                result = self.extract(
                    str(audio_file),
                    str(output_file),
                    transcript=transcript,
                    language=language
                )
                results.append(result)
            except Exception as e:
                self.logger.error(f"Failed: {str(e)}")
        
        self.logger.info(f"\n✓ Batch processing complete: {len(results)}/{len(audio_files)} succeeded")
        return results