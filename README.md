# classroom-feature-extraction

Audio feature extraction: MFCC, prosodic, and linguistic features

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## ✨ Features

- MFCC features
- Prosodic features (pitch, energy)
- Pause statistics
- Feature aggregation

---

## 🚀 Quick Setup (5 minutes)

### 1. Clone Repository

```bash
git clone https://github.com/AnhNgone/classroom-feature-extraction.git
cd classroom-feature-extraction
```

### 2. Create Virtual Environment

```bash
# Create venv
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import src; print('✅ Setup complete!')"
```

---

## 📖 Usage

### Python API

```python
from src.extraction.extraction_pipeline import FeatureExtractionPipeline
from src.utils.config import Config

# Load config
config = Config('configs/feature_config.yaml')

# Create pipeline
pipeline = FeatureExtractionPipeline(config)

# Use pipeline
result = pipeline.process(...)
print(result)
```

### Command Line

```bash
python scripts/04_extract_features.py --help
```

---

## 🧪 Testing

### Quick Test

```bash
# Run tests
pytest tests/test_feature_extraction.py -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

### Manual Test

```python
# Test import
from src.extraction.extraction_pipeline import FeatureExtractionPipeline
print("✅ Import successful!")
```

---

## ⚙️ Configuration

Edit `configs/feature_config.yaml` to customize parameters.

See config file for detailed documentation.

---

## 🔗 Related Repositories

Part of **Classroom Emotion Recognition System**:

- [classroom-emotion-core](https://github.com/AnhNgone/classroom-emotion-core) - Pipeline orchestration
- [classroom-audio-preprocessing](https://github.com/AnhNgone/classroom-audio-preprocessing) - Audio preprocessing
- [classroom-speaker-processing](https://github.com/AnhNgone/classroom-speaker-processing) - Speaker diarization
- [classroom-feature-extraction](https://github.com/AnhNgone/classroom-feature-extraction) - Feature extraction
- [classroom-emotion-models](https://github.com/AnhNgone/classroom-emotion-models) - Emotion models

---

## 🛠️ Troubleshooting

### Import Error

```bash
# Verify structure
ls src/

# Create __init__.py if missing
touch src/__init__.py
```

### Module Not Found

```bash
# Reinstall dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📄 License

MIT License - See LICENSE file for details

---

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create feature branch: `git checkout -b feature/NewFeature`
3. Commit changes: `git commit -m 'Add NewFeature'`
4. Push to branch: `git push origin feature/NewFeature`
5. Open Pull Request

---

**Need help?** Open an issue on GitHub!
