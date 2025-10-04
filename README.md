<p align="center">
  <img src="https://i.imgur.com/qJwelkj.png" width="350" height="350">
</p>

<h1 align="center">PIKA - Pokemon Image Classification & Pokedex App</h1>

<p align="center">
  <strong>A modern deep learning application for Pokemon identification using computer vision</strong>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#installation">Installation</a> •
  <a href="#usage">Usage</a> •
  <a href="#models">Models</a> •
  <a href="#dataset">Dataset</a> •
  <a href="#mobile-deployment">Mobile</a> •
  <a href="#contributing">Contributing</a>
</p>

---

## Overview

PIKA is a Pokemon identification system that combines deep learning with a mobile-friendly Pokedex application. Take a photo of a Pokemon (toy, card, or screen), and the app will identify it and display detailed information from the Pokedex.

**What's New in v2.0:**
- 🚀 Modern model architectures (EfficientNet, MobileNetV3)
- 📱 Optimized for mobile deployment with TensorFlow Lite
- 🔍 Advanced image quality validation
- ⚙️ Configurable paths and settings
- 📊 Comprehensive training metrics and visualization
- 🛠️ Improved data pipeline and augmentation

---

## Features

### Core Functionality
- **Real-time Pokemon Classification**: Identify Pokemon from camera or images
- **Interactive Pokedex**: Browse all Pokemon with images and information
- **Multi-language Support**: English, Japanese, Korean, Chinese, French, German, Russian
- **Mobile-Optimized**: Runs efficiently on iOS and Android devices

### Model Architectures
- **EfficientNet**: State-of-the-art accuracy with efficient computation
- **MobileNetV3**: Optimized for mobile devices (small and large variants)
- **VGG16 with ImageNet**: Transfer learning from pre-trained weights
- **AlexNet**: Classic architecture (legacy support)

### Data Pipeline
- **Image Quality Validation**: Blur detection, size validation, duplicate detection
- **Modern Data Augmentation**: Rotation, zoom, shift, flip, shear
- **Multiple Data Sources**: Support for Kaggle datasets, PokeAPI, custom scrapers

### Mobile Deployment
- **TensorFlow Lite Conversion**: Multiple quantization options
- **Model Optimization**: Dynamic, Float16, and Int8 quantization
- **Size Reduction**: Up to 4x smaller models with minimal accuracy loss

---

## App Screenshots

<p align="center">
  <img src="https://i.imgur.com/DskuxTZ.png" width="350">
  <img src="https://i.imgur.com/yOanizo.png" width="350">
</p>

---

## Installation

### Prerequisites
- Python 3.8 or higher
- pip or conda package manager
- (Optional) CUDA-capable GPU for faster training

### Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/MattGroho/PIKA.git
   cd PIKA
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download or prepare your dataset**
   - Option A: Use existing dataset from [Kaggle](https://www.kaggle.com/datasets/vishalsubbiah/pokemon-images-and-types)
   - Option B: Download official sprites using PokeAPI:
     ```bash
     python data/modern_scraper.py --output ./data/pokemon_images --use-pokeapi
     ```
   - Option C: Use your own curated dataset

5. **Configure paths** (optional)
   - Edit `config.py` to set your data directory:
     ```python
     DATA_DIR = Path('/path/to/your/pokemon/images')
     ```
   - Or set environment variable:
     ```bash
     export PIKA_DATA_DIR=/path/to/your/pokemon/images
     ```

---

## Usage

### Training a Model

1. **Configure training settings** in `main.py`:
   ```python
   model_type = 'EfficientNet'  # Options: EfficientNet, MobileNet, VGG16_IN, VGG16, AlexNet
   train = True
   ```

2. **Start training**:
   ```bash
   python main.py
   ```

3. **Monitor training**:
   - Training progress is displayed in the console
   - Training history plots are saved to `models/saved/<model_type>/`
   - Best models are automatically saved based on validation accuracy

### Running the Pokedex App

1. **Configure app settings** in `main.py`:
   ```python
   model_type = 'EfficientNet'  # Choose your trained model
   train = False  # Set to False to run the app
   ```

2. **Launch the app**:
   ```bash
   python main.py
   ```

3. **Using the app**:
   - Browse Pokemon in the Pokedex screen
   - Tap the camera button to identify a Pokemon
   - Take a photo and the app will classify it
   - View detailed Pokemon information

### Validating Your Dataset

Check image quality before training:
```bash
python data/image_validator.py /path/to/dataset --output validation_report.txt
```

This will check for:
- Blurry images
- Images that are too small or too large
- Duplicate or near-duplicate images
- Corrupted files

### Converting Models for Mobile

Convert a trained model to TensorFlow Lite:
```bash
# Convert with all quantization variants
python models/model_converter.py models/saved/EfficientNet/best_model.h5 --quantize all --benchmark

# Convert with specific quantization
python models/model_converter.py models/saved/EfficientNet/best_model.h5 --quantize float16
```

---

## Models

### Performance Comparison

| Model | Parameters | Size (MB) | Top-1 Acc* | Top-3 Acc* | Inference (ms)** |
|-------|-----------|-----------|------------|------------|------------------|
| EfficientNetB0 | 5.3M | 21 | ~85% | ~95% | 45 |
| MobileNetV3-Small | 2.5M | 10 | ~82% | ~93% | 25 |
| MobileNetV3-Large | 5.4M | 21 | ~84% | ~94% | 40 |
| VGG16 (ImageNet) | 138M | 528 | ~80% | ~92% | 120 |
| AlexNet | 60M | 233 | ~75% | ~88% | 80 |

*Accuracy depends on dataset quality and size
**Inference time on mobile device (approximate)

### Model Selection Guide

- **Best Overall**: EfficientNet - Great balance of accuracy and efficiency
- **Mobile Deployment**: MobileNetV3-Small - Fastest inference, smallest size
- **High Accuracy**: EfficientNet or MobileNetV3-Large
- **Legacy/Research**: VGG16, AlexNet

### Training Tips

1. **Start with transfer learning**: Use pre-trained ImageNet weights
2. **Two-phase training**:
   - Phase 1: Train only top layers (faster)
   - Phase 2: Fine-tune entire model (better accuracy)
3. **Data augmentation**: Essential for small datasets
4. **Early stopping**: Prevent overfitting
5. **Learning rate scheduling**: Improve convergence

---

## Dataset

### Current Dataset
- **Pokemon Coverage**: Generation 1 (151 Pokemon)
- **Source**: Mixed (Kaggle, PokeAPI, custom collection)
- **Image Types**: Plush toys, official artwork, game sprites
- **Kaggle Dataset**: [First 25 Pokemon Images](https://www.kaggle.com/matthewgrohotolski/first-25-pokemon-images)

### Dataset Structure
```
data/pokemon_images/
├── Bulbasaur/
│   ├── 0.jpg
│   ├── 1.jpg
│   └── ...
├── Charmander/
│   ├── 0.jpg
│   └── ...
└── ...
```

### Recommended Datasets

1. **PokeAPI Official Sprites** (Recommended for starting)
   ```bash
   python data/modern_scraper.py --use-pokeapi --output ./data/pokemon_sprites
   ```

2. **Kaggle Datasets**:
   - [Pokemon Images and Types](https://www.kaggle.com/datasets/vishalsubbiah/pokemon-images-and-types)
   - [Pokemon Image Dataset](https://www.kaggle.com/datasets/kvpratama/pokemon-images-dataset)

3. **Custom Collection**: For best results, manually curate high-quality images

### Data Quality Guidelines

- **Minimum resolution**: 100x100 pixels
- **Preferred resolution**: 224x224 or higher
- **File format**: JPG or PNG
- **Images per Pokemon**: 50-200 for good results
- **Variety**: Different angles, lighting, backgrounds
- **Quality**: Clear, in-focus images

---

## Mobile Deployment

### Building for Mobile

The app uses Kivy/KivyMD for cross-platform mobile deployment.

#### iOS Deployment
1. Install buildozer: `pip install buildozer`
2. Configure `buildozer.spec` for iOS
3. Build: `buildozer ios debug`

#### Android Deployment
1. Install buildozer: `pip install buildozer`
2. Configure `buildozer.spec` for Android
3. Build: `buildozer android debug`

### Using TensorFlow Lite Models

The converted TFLite models can be used in native mobile apps:

**Android (Kotlin/Java)**:
```kotlin
val interpreter = Interpreter(loadModelFile())
interpreter.run(inputBuffer, outputBuffer)
```

**iOS (Swift)**:
```swift
let interpreter = try Interpreter(modelPath: modelPath)
try interpreter.invoke()
```

---

## Project Structure

```
PIKA/
├── app/                    # Kivy mobile application
│   ├── MainApp.py         # Main app logic
│   └── capture/           # Captured images
├── data/                   # Data utilities
│   ├── image_validator.py # Image quality validation
│   └── modern_scraper.py  # Modern web scraper
├── models/                 # Model implementations
│   ├── AlexNet.py         # AlexNet architecture
│   ├── VGG16.py           # VGG16 architecture
│   ├── VGG16_IN.py        # VGG16 with ImageNet
│   ├── EfficientNet.py    # EfficientNet (modern)
│   ├── MobileNetV3.py     # MobileNetV3 (mobile-optimized)
│   ├── model_converter.py # TFLite conversion utilities
│   └── saved/             # Saved model checkpoints
├── PokeDex/               # Pokedex data and images
│   ├── PokeDex.py         # Pokedex class
│   ├── images/            # Pokemon reference images
│   └── *.json             # Multi-language Pokemon data
├── config.py              # Configuration settings
├── main.py                # Main training/app entry point
├── helper.py              # Utility functions
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

---

## Configuration

All configuration is centralized in `config.py`:

### Key Configuration Options

```python
# Data directories
DATA_DIR = Path('data/pokemon_images')
POKEDEX_DIR = Path('PokeDex')

# Training parameters
TRAINING_CONFIG = {
    'epochs': 300,
    'batch_size': 50,
    'learning_rate': 0.001,
    'early_stopping_patience': 20
}

# Data augmentation
AUGMENTATION_CONFIG = {
    'rotation_range': 20,
    'zoom_range': 0.2,
    'horizontal_flip': True
}
```

### Environment Variables

- `PIKA_DATA_DIR`: Override default data directory

---

## Known Limitations

1. **Dataset Coverage**: Currently limited to Generation 1 Pokemon (151 species)
2. **Image Types**: Works best with plush toys and official artwork; may struggle with:
   - Hand-drawn images
   - Heavily stylized fan art
   - Partial or obscured Pokemon
3. **Lighting Conditions**: Performance degrades in poor lighting
4. **Similar Pokemon**: May confuse visually similar Pokemon (e.g., Nidoran♂/♀)
5. **Mobile Performance**: Inference time varies by device (25-120ms typical)

---

## Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError: No module named 'tensorflow'`
- **Solution**: Install dependencies: `pip install -r requirements.txt`

**Issue**: Model training is very slow
- **Solution**:
  - Use a GPU if available
  - Reduce batch size
  - Use a smaller model (MobileNetV3-Small)

**Issue**: Low accuracy on validation set
- **Solution**:
  - Increase dataset size (aim for 100+ images per Pokemon)
  - Improve data quality (remove blurry/incorrect images)
  - Use data augmentation
  - Try transfer learning with ImageNet weights

**Issue**: App crashes on mobile
- **Solution**:
  - Use quantized TFLite model (smaller, faster)
  - Reduce input image resolution
  - Check memory usage

**Issue**: Camera not working in Kivy app
- **Solution**:
  - Check camera permissions
  - Update Kivy to latest version
  - Test on physical device (emulators may have issues)

---

## Contributing

Contributions are welcome! Here are some ways you can help:

### Areas for Improvement

1. **Dataset Expansion**:
   - Add more Pokemon generations
   - Collect more diverse images per Pokemon
   - Improve data quality

2. **Model Improvements**:
   - Experiment with newer architectures (Vision Transformers, ConvNeXt)
   - Implement ensemble methods
   - Add confidence thresholds

3. **App Features**:
   - Add Pokemon comparison mode
   - Implement favorites/collection tracking
   - Add AR features
   - Support for shiny Pokemon variants

4. **Documentation**:
   - Add more usage examples
   - Create video tutorials
   - Translate documentation

### How to Contribute

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Test thoroughly
5. Submit a pull request

---

## Citation

If you use this project in your research or work, please cite:

```bibtex
@software{pika_pokedex,
  author = {Grohotolski, Matthew},
  title = {PIKA: Pokemon Image Classification and Pokedex App},
  year = {2020},
  url = {https://github.com/MattGroho/PIKA}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- **Pokemon Company**: For creating Pokemon
- **PokeAPI**: For providing Pokemon data and sprites
- **Kaggle Community**: For sharing Pokemon datasets
- **TensorFlow/Keras Team**: For excellent deep learning frameworks
- **Kivy Team**: For cross-platform mobile framework

---

## Resources

### Datasets
- [PokeAPI](https://pokeapi.co/) - Official Pokemon data
- [Kaggle Pokemon Datasets](https://www.kaggle.com/search?q=pokemon+images)
- [Hugging Face Pokemon Datasets](https://huggingface.co/datasets?search=pokemon)

### Documentation
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Kivy Documentation](https://kivy.org/doc/stable/)
- [TensorFlow Lite Guide](https://www.tensorflow.org/lite/guide)

### Related Projects
- [Pokemon Classification with CNN](https://github.com/topics/pokemon-classification)
- [Pokedex Apps](https://github.com/topics/pokedex)

---

## Contact

**Matthew Grohotolski**
- GitHub: [@MattGroho](https://github.com/MattGroho)
- Project Link: [https://github.com/MattGroho/PIKA](https://github.com/MattGroho/PIKA)

---

<p align="center">
  Made with ❤️ for Pokemon fans and ML enthusiasts
</p>
