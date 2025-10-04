"""
Configuration file for PIKA Pokemon Pokedex application.
Centralizes all paths and settings to avoid hardcoded values.
"""
import os
from pathlib import Path

# Get the project root directory (where this config.py file is located)
PROJECT_ROOT = Path(__file__).parent.absolute()

# Data directories
DATA_DIR = os.getenv('PIKA_DATA_DIR', PROJECT_ROOT / 'data' / 'pokemon_images')
POKEDEX_DIR = PROJECT_ROOT / 'PokeDex'
POKEDEX_IMAGES_DIR = POKEDEX_DIR / 'images'

# Model directories
MODELS_DIR = PROJECT_ROOT / 'models'
SAVED_MODELS_DIR = MODELS_DIR / 'saved'
ALEXNET_MODELS_DIR = SAVED_MODELS_DIR / 'AlexNet'
VGG16_MODELS_DIR = SAVED_MODELS_DIR / 'VGG16'
VGG16_IN_MODELS_DIR = SAVED_MODELS_DIR / 'VGG16_IN'
EFFICIENTNET_MODELS_DIR = SAVED_MODELS_DIR / 'EfficientNet'
MOBILENET_MODELS_DIR = SAVED_MODELS_DIR / 'MobileNet'

# App directories
APP_DIR = PROJECT_ROOT / 'app'
CAPTURE_DIR = APP_DIR / 'capture'

# Ensure necessary directories exist
for directory in [DATA_DIR, SAVED_MODELS_DIR, ALEXNET_MODELS_DIR, 
                  VGG16_MODELS_DIR, VGG16_IN_MODELS_DIR, EFFICIENTNET_MODELS_DIR,
                  MOBILENET_MODELS_DIR, CAPTURE_DIR]:
    Path(directory).mkdir(parents=True, exist_ok=True)

# Model configuration
MODEL_CONFIG = {
    'AlexNet': {
        'saved_model': ALEXNET_MODELS_DIR / 'model_epoch_264',
        'target_size': (277, 277),
        'input_shape': (277, 277, 3)
    },
    'VGG16': {
        'saved_model': VGG16_MODELS_DIR / 'model_epoch_1',
        'target_size': (224, 224),
        'input_shape': (224, 224, 3)
    },
    'VGG16_IN': {
        'saved_model': VGG16_IN_MODELS_DIR / 'model_epoch_122',
        'target_size': (224, 224),
        'input_shape': (224, 224, 3)
    },
    'EfficientNet': {
        'saved_model': EFFICIENTNET_MODELS_DIR / 'best_model.h5',
        'target_size': (224, 224),
        'input_shape': (224, 224, 3)
    },
    'MobileNet': {
        'saved_model': MOBILENET_MODELS_DIR / 'best_model.h5',
        'target_size': (224, 224),
        'input_shape': (224, 224, 3)
    }
}

# Training parameters
TRAINING_CONFIG = {
    'epochs': 300,
    'batch_size': 50,
    'validation_split': 0.2,
    'learning_rate': 0.001,
    'early_stopping_patience': 20,
    'reduce_lr_patience': 10,
    'reduce_lr_factor': 0.5
}

# Data augmentation parameters
AUGMENTATION_CONFIG = {
    'rescale': 1.0 / 255,
    'shear_range': 0.2,
    'zoom_range': 0.2,
    'horizontal_flip': True,
    'rotation_range': 20,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'fill_mode': 'nearest'
}

# App configuration
APP_CONFIG = {
    'window_size': (300, 500),
    'theme_color': 'Red',
    'default_language': 'en',
    'camera_resolution': (224, 224)
}

# Scraper configuration
SCRAPER_CONFIG = {
    'default_output_dir': PROJECT_ROOT / 'data' / 'scraped_images',
    'max_images_per_pokemon': 120,
    'scroll_iterations': 100,
    'delay_between_pokemon': 5,
    'delay_between_images': 0.2
}

# Image preprocessing configuration
PREPROCESSING_CONFIG = {
    'fix_glare': True,
    'save_updated_images': False,  # Changed to False to avoid overwriting originals
    'mask_type': 1
}

# Pokemon data
POKEMON_NAMES_GEN1 = [
    'Abra', 'Aerodactyl', 'Alakazam', 'Arbok', 'Arcanine', 'Articuno', 'Beedrill', 
    'Bellsprout', 'Blastoise', 'Bulbasaur', 'Butterfree', 'Caterpie', 'Chansey', 
    'Charizard', 'Charmander', 'Charmeleon', 'Clefable', 'Clefairy', 'Cloyster', 
    'Cubone', 'Dewgong', 'Diglett', 'Ditto', 'Dodrio', 'Doduo', 'Dragonair', 
    'Dragonite', 'Dratini', 'Drowzee', 'Dugtrio', 'Eevee', 'Ekans', 'Electabuzz', 
    'Electrode', 'Exeggcute', 'Exeggutor', "Farfetch'd", 'Fearow', 'Flareon', 
    'Gastly', 'Gengar', 'Geodude', 'Gloom', 'Golbat', 'Goldeen', 'Golduck', 
    'Golem', 'Graveler', 'Grimer', 'Growlithe', 'Gyarados', 'Haunter', 'Hitmonchan', 
    'Hitmonlee', 'Horsea', 'Hypno', 'Ivysaur', 'Jigglypuff', 'Jolteon', 'Jynx', 
    'Kabuto', 'Kabutops', 'Kadabra', 'Kakuna', 'Kangaskhan', 'Kingler', 'Koffing', 
    'Krabby', 'Lapras', 'Lickitung', 'Machamp', 'Machoke', 'Machop', 'Magikarp', 
    'Magmar', 'Magnemite', 'Magneton', 'Mankey', 'Marowak', 'Meowth', 'Metapod', 
    'Mew', 'Mewtwo', 'Moltres', 'Mr.Mime', 'Muk', 'Nidoking', 'Nidoqueen', 
    'NidoranF', 'NidoranM', 'Nidorina', 'Nidorino', 'Ninetales', 'Oddish', 
    'Omanyte', 'Omastar', 'Onix', 'Paras', 'Parasect', 'Persian', 'Pidgeot', 
    'Pidgeotto', 'Pidgey', 'Pikachu', 'Pinsir', 'Poliwag', 'Poliwhirl', 'Poliwrath', 
    'Ponyta', 'Porygon', 'Primeape', 'Psyduck', 'Raichu', 'Rapidash', 'Raticate', 
    'Rattata', 'Rhydon', 'Rhyhorn', 'Sandshrew', 'Sandslash', 'Scyther', 'Seadra', 
    'Seaking', 'Seel', 'Shellder', 'Slowbro', 'Slowpoke', 'Snorlax', 'Spearow', 
    'Squirtle', 'Starmie', 'Staryu', 'Tangela', 'Tauros', 'Tentacool', 'Tentacruel',
    'Vaporeon', 'Venomoth', 'Venonat', 'Venusaur', 'Victreebel', 'Vileplume', 
    'Voltorb', 'Vulpix', 'Wartortle', 'Weedle', 'Weepinbell', 'Weezing', 
    'Wigglytuff', 'Zapdos', 'Zubat'
]

