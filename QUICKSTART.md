# PIKA Quick Start Guide

Get up and running with PIKA in 5 minutes!

## Prerequisites

- Python 3.8+
- 2GB free disk space
- (Optional) GPU for faster training

## Installation

```bash
# Clone the repository
git clone https://github.com/MattGroho/PIKA.git
cd PIKA

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Test with Pre-trained Model

If you have a pre-trained model, you can test it immediately:

```bash
# Edit main.py
# Set: train = False
# Set: model_type = 'VGG16_IN'  # or your model type

# Run the app
python main.py
```

## Training Your First Model

### Option 1: Using PokeAPI (Fastest)

```bash
# Download official Pokemon sprites
python data/modern_scraper.py --output ./data/pokemon_images --use-pokeapi

# This will download sprites for all Gen 1 Pokemon
# Takes about 5 minutes
```

### Option 2: Using Kaggle Dataset (Recommended)

1. Download dataset from [Kaggle](https://www.kaggle.com/datasets/vishalsubbiah/pokemon-images-and-types)
2. Extract to `./data/pokemon_images/`
3. Validate the dataset:
   ```bash
   python data/image_validator.py ./data/pokemon_images
   ```

### Train the Model

1. **Configure training** in `main.py`:
   ```python
   model_type = 'EfficientNet'  # Modern, efficient model
   train = True
   ```

2. **Set your data directory** in `config.py`:
   ```python
   DATA_DIR = Path('./data/pokemon_images')
   ```

3. **Start training**:
   ```bash
   python main.py
   ```

4. **Monitor progress**:
   - Watch console output for accuracy/loss
   - Training plots saved to `models/saved/EfficientNet/`
   - Best model automatically saved

### Expected Training Time

| Model | Dataset Size | GPU | CPU |
|-------|-------------|-----|-----|
| EfficientNet | 25 Pokemon | 10 min | 45 min |
| EfficientNet | 151 Pokemon | 45 min | 3 hours |
| MobileNetV3-Small | 25 Pokemon | 8 min | 30 min |
| MobileNetV3-Small | 151 Pokemon | 30 min | 2 hours |

## Running the Pokedex App

1. **Configure app** in `main.py`:
   ```python
   model_type = 'EfficientNet'
   train = False  # Important!
   ```

2. **Run the app**:
   ```bash
   python main.py
   ```

3. **Use the app**:
   - Browse Pokemon in the list
   - Click camera button
   - Take a photo of a Pokemon
   - View identification results

## Converting for Mobile

```bash
# Convert your trained model
python models/model_converter.py \
    models/saved/EfficientNet/best_model.h5 \
    --quantize all \
    --benchmark

# This creates:
# - model.tflite (standard)
# - model_quantized_dynamic.tflite (smaller)
# - model_quantized_float16.tflite (smallest, good accuracy)
# - model_quantized_int8.tflite (smallest, may need tuning)
```

## Common Commands

### Validate Dataset
```bash
python data/image_validator.py /path/to/dataset --output report.txt
```

### Download Pokemon Sprites
```bash
python data/modern_scraper.py --use-pokeapi --output ./data/sprites
```

### Train Specific Model
```bash
# Edit main.py and set:
model_type = 'MobileNet'  # or 'EfficientNet', 'VGG16_IN'
train = True
```

### Convert Model
```bash
python models/model_converter.py path/to/model.h5 --quantize float16
```

## Tips for Best Results

### Dataset Quality
- **Minimum**: 50 images per Pokemon
- **Recommended**: 100-200 images per Pokemon
- **Variety**: Different angles, lighting, backgrounds
- **Quality**: Clear, in-focus images

### Training
- Start with **EfficientNet** for best balance
- Use **MobileNetV3-Small** for mobile deployment
- Enable **fine-tuning** for better accuracy
- Use **early stopping** to prevent overfitting

### Mobile Deployment
- Use **float16 quantization** for best size/accuracy trade-off
- Test on actual device (emulators may be slower)
- Reduce input size if inference is too slow

## Troubleshooting

### "No module named 'tensorflow'"
```bash
pip install -r requirements.txt
```

### "Cannot find data directory"
Edit `config.py` and set:
```python
DATA_DIR = Path('/absolute/path/to/your/data')
```

### Training is very slow
- Use a GPU if available
- Reduce batch size: `batch_size = 16`
- Use smaller model: `model_type = 'MobileNet'`

### Low accuracy
- Increase dataset size
- Validate data quality: `python data/image_validator.py`
- Use data augmentation (already enabled)
- Train longer: `epochs = 500`

## Next Steps

1. **Improve Dataset**: Add more images, validate quality
2. **Experiment with Models**: Try different architectures
3. **Deploy to Mobile**: Build iOS/Android app
4. **Expand Coverage**: Add more Pokemon generations
5. **Contribute**: Share improvements with the community

## Resources

- **Full Documentation**: See [README.md](README.md)
- **Configuration Guide**: See `config.py`
- **Model Details**: See `models/` directory
- **Issues**: [GitHub Issues](https://github.com/MattGroho/PIKA/issues)

---

Happy Pokemon hunting! 🎮✨

