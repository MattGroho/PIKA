import pandas as pd

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model

from app.MainApp import MainApp
from helper import plot_image_counts, show_fact
from models.VGG16 import VGG16
from models.VGG16_IN import VGG16_IN
from models.AlexNet import AlexNet
from models.EfficientNet import EfficientNet
from models.MobileNetV3 import MobileNetV3
from PokeDex.PokeDex import PokeDex
from config import (
    DATA_DIR, POKEDEX_DIR, POKEDEX_IMAGES_DIR, MODEL_CONFIG,
    TRAINING_CONFIG, AUGMENTATION_CONFIG, PROJECT_ROOT
)


def main():
    # Define final variables
    model_type = 'VGG16_IN'  # Options include AlexNet, VGG16, VGG16_IN, EfficientNet, MobileNet
    train = False  # True if training new model, False if launching application

    # Get configuration from config.py
    data_dir = str(DATA_DIR)
    pokedex_dir = str(POKEDEX_IMAGES_DIR)

    # Get model-specific configuration
    model_config = MODEL_CONFIG.get(model_type)
    if model_config is None:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(MODEL_CONFIG.keys())}")

    saved_model_dir = str(model_config['saved_model'])
    target_size = model_config['target_size']

    # Training / testing parameters from config
    epochs = TRAINING_CONFIG['epochs']
    batch_size = TRAINING_CONFIG['batch_size']

    model = None

    # Initialize PokeDex in English
    pokedex = PokeDex('en')

    # Use augmentation config
    train_datagen = ImageDataGenerator(
        rescale=AUGMENTATION_CONFIG['rescale'],
        shear_range=AUGMENTATION_CONFIG['shear_range'],
        zoom_range=AUGMENTATION_CONFIG['zoom_range'],
        horizontal_flip=AUGMENTATION_CONFIG['horizontal_flip'],
        rotation_range=AUGMENTATION_CONFIG['rotation_range'],
        width_shift_range=AUGMENTATION_CONFIG['width_shift_range'],
        height_shift_range=AUGMENTATION_CONFIG['height_shift_range'],
        fill_mode=AUGMENTATION_CONFIG['fill_mode'],
        validation_split=TRAINING_CONFIG['validation_split']
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        subset='training')  # set as training data

    test_gen = train_datagen.flow_from_directory(
        data_dir,  # same directory as training data
        target_size=target_size,
        batch_size=batch_size,
        subset='validation')  # set as validation data

    label_dict = train_gen.class_indices

    if model_type == 'AlexNet':
        model = AlexNet(train_gen, test_gen, epochs=epochs, batch_size=batch_size)
    elif model_type == 'VGG16':
        model = VGG16(train_gen, test_gen, epochs=epochs, batch_size=batch_size)
    elif model_type == 'VGG16_IN':
        model = VGG16_IN(train_gen, test_gen, epochs=epochs, batch_size=batch_size)
    elif model_type == 'EfficientNet':
        model = EfficientNet(train_gen, test_gen, epochs=epochs, batch_size=batch_size)
    elif model_type == 'MobileNet':
        model = MobileNetV3(train_gen, test_gen, epochs=epochs, batch_size=batch_size, model_size='small')

    print("Finished initializing model")

    if train:
        model.train()
    else:
        loaded_model = load_model(saved_model_dir)

        # Load pokemon info dataset
        df = pd.read_csv(str(POKEDEX_DIR / 'Pokemon Info.csv'), encoding="ISO-8859-1")

        app = MainApp(loaded_model, df, pokedex, pokedex_dir, label_dict, train_gen.num_classes, target_size)
        app.run()


main()
