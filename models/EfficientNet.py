"""
EfficientNet model for Pokemon classification.
Uses transfer learning with EfficientNetB0 pre-trained on ImageNet.
"""
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.applications import EfficientNetB0

try:
    from config import TRAINING_CONFIG, EFFICIENTNET_MODELS_DIR
except ImportError:
    TRAINING_CONFIG = {'learning_rate': 0.001}
    EFFICIENTNET_MODELS_DIR = 'models/saved/EfficientNet'


class EfficientNet:
    """
    EfficientNet model wrapper for Pokemon classification.
    
    EfficientNet is a modern, efficient architecture that achieves better accuracy
    with fewer parameters compared to older models like VGG16 or AlexNet.
    """
    
    def __init__(self, train_gen, test_gen, epochs=50, batch_size=32):
        """
        Initialize EfficientNet model.
        
        Args:
            train_gen: Training data generator
            test_gen: Validation/test data generator
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        self.epochs = epochs
        self.batch_size = batch_size
        self.train_gen = train_gen
        self.test_gen = test_gen

    def build_model(self):
        """
        Build EfficientNet model with transfer learning.
        
        Returns:
            Compiled Keras model
        """
        # Load pre-trained EfficientNetB0 without top layers
        base_model = EfficientNetB0(
            include_top=False,
            weights='imagenet',
            input_shape=(224, 224, 3),
            pooling=None
        )
        
        # Freeze the base model initially
        base_model.trainable = False
        
        # Build the model
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dense(512, activation='relu'),
            Dropout(0.3),
            Dense(256, activation='relu'),
            Dropout(0.3),
            Dense(self.train_gen.num_classes, activation='softmax', name='output')
        ])
        
        return model, base_model

    def train(self, fine_tune=True, fine_tune_at=100):
        """
        Train the EfficientNet model.
        
        Args:
            fine_tune: Whether to fine-tune the base model after initial training
            fine_tune_at: Layer index from which to start fine-tuning
        
        Returns:
            Trained model
        """
        model, base_model = self.build_model()
        
        # Compile model with initial learning rate
        learning_rate = TRAINING_CONFIG.get('learning_rate', 0.001)
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
        )
        
        # Print model summary
        print("\n" + "="*80)
        print("MODEL ARCHITECTURE")
        print("="*80)
        model.summary()
        print("="*80 + "\n")
        
        # Define callbacks
        callbacks = [
            ModelCheckpoint(
                filepath=f"{EFFICIENTNET_MODELS_DIR}/model_epoch_{{epoch:03d}}_val_acc_{{val_accuracy:.4f}}.h5",
                save_best_only=True,
                monitor="val_accuracy",
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_accuracy',
                patience=TRAINING_CONFIG.get('early_stopping_patience', 20),
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=TRAINING_CONFIG.get('reduce_lr_factor', 0.5),
                patience=TRAINING_CONFIG.get('reduce_lr_patience', 10),
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Phase 1: Train only the top layers
        print("\n" + "="*80)
        print("PHASE 1: Training top layers only")
        print("="*80 + "\n")
        
        history = model.fit(
            self.train_gen,
            steps_per_epoch=self.train_gen.samples // self.batch_size,
            validation_data=self.test_gen,
            validation_steps=self.test_gen.samples // self.batch_size,
            epochs=self.epochs // 2 if fine_tune else self.epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        # Phase 2: Fine-tune the model (optional)
        if fine_tune:
            print("\n" + "="*80)
            print(f"PHASE 2: Fine-tuning from layer {fine_tune_at}")
            print("="*80 + "\n")
            
            # Unfreeze the base model from fine_tune_at layer onwards
            base_model.trainable = True
            for layer in base_model.layers[:fine_tune_at]:
                layer.trainable = False
            
            # Recompile with lower learning rate for fine-tuning
            model.compile(
                optimizer=Adam(learning_rate=learning_rate / 10),
                loss='categorical_crossentropy',
                metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
            )
            
            # Continue training
            history_fine = model.fit(
                self.train_gen,
                steps_per_epoch=self.train_gen.samples // self.batch_size,
                validation_data=self.test_gen,
                validation_steps=self.test_gen.samples // self.batch_size,
                epochs=self.epochs,
                initial_epoch=len(history.history['loss']),
                callbacks=callbacks,
                verbose=1
            )
            
            # Combine histories
            for key in history.history.keys():
                history.history[key].extend(history_fine.history[key])
        
        # Plot training history
        self.plot_history(history.history)
        
        # Save final model
        final_model_path = f"{EFFICIENTNET_MODELS_DIR}/final_model.h5"
        model.save(final_model_path)
        print(f"\nFinal model saved to: {final_model_path}")
        
        return model

    def plot_history(self, history):
        """
        Plot training history.
        
        Args:
            history: Training history dictionary
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(history['accuracy'], label='Train Accuracy')
        axes[0, 0].plot(history['val_accuracy'], label='Val Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(history['loss'], label='Train Loss')
        axes[0, 1].plot(history['val_loss'], label='Val Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Top-3 Accuracy
        if 'top_3_accuracy' in history:
            axes[1, 0].plot(history['top_3_accuracy'], label='Train Top-3 Acc')
            axes[1, 0].plot(history['val_top_3_accuracy'], label='Val Top-3 Acc')
            axes[1, 0].set_title('Top-3 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Learning rate (if available)
        if 'lr' in history:
            axes[1, 1].plot(history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('LR')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(f"{EFFICIENTNET_MODELS_DIR}/training_history.png", dpi=150)
        print(f"Training history plot saved to: {EFFICIENTNET_MODELS_DIR}/training_history.png")
        plt.show()

    def evaluate(self, model):
        """
        Evaluate the model on test data.
        
        Args:
            model: Trained Keras model
        
        Returns:
            Evaluation metrics
        """
        print("\n" + "="*80)
        print("EVALUATING MODEL")
        print("="*80 + "\n")
        
        results = model.evaluate(self.test_gen, verbose=1)
        
        print("\nTest Results:")
        for metric_name, value in zip(model.metrics_names, results):
            print(f"  {metric_name}: {value:.4f}")
        
        return results

