"""
Script to extract features from separated speaker audio
Usage: python scripts/04_extract_features.py --input data/separated/session/ \
       --output data/features/session/
"""
import argparse
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.utils.config import Config
from src.feature_extraction.feature_pipeline import FeatureExtractionPipeline

def main():
    parser = argparse.ArgumentParser(description='Extract audio features')
    parser.add_argument('--input', required=True, 
                       help='Input audio file or directory')
    parser.add_argument('--output', required=True, help='Output directory')
    parser.add_argument('--config', default='configs/feature_config.yaml',
                       help='Config file path')
    parser.add_argument('--batch', action='store_true',
                       help='Process all files in input directory')
    args = parser.parse_args()
    
    # Load config
    config = Config(args.config)
    
    # Initialize pipeline
    pipeline = FeatureExtractionPipeline(config)
    
    # Process
    if args.batch:
        print(f"Processing batch from: {args.input}")
        pipeline.extract_batch(args.input, args.output)
    else:
        print(f"Processing: {args.input}")
        output_file = Path(args.output) / f"{Path(args.input).stem}_features.npy"
        pipeline.extract(args.input, str(output_file))
    
    print("\n✓ Feature extraction complete!")

if __name__ == '__main__':
    main()
