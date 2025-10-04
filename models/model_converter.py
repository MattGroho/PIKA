"""
Model conversion utilities for mobile deployment.
Converts Keras models to TensorFlow Lite with various optimization options.
"""
import tensorflow as tf
import numpy as np
from pathlib import Path
import json


class ModelConverter:
    """
    Convert and optimize models for mobile deployment.
    """
    
    def __init__(self, model_path, output_dir=None):
        """
        Initialize model converter.
        
        Args:
            model_path: Path to saved Keras model (.h5 or SavedModel)
            output_dir: Directory to save converted models
        """
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir) if output_dir else self.model_path.parent
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Loading model from: {self.model_path}")
        self.model = tf.keras.models.load_model(str(self.model_path))
        print("Model loaded successfully")
    
    def convert_to_tflite(self, quantize=False, quantize_type='dynamic'):
        """
        Convert model to TensorFlow Lite format.
        
        Args:
            quantize: Whether to apply quantization
            quantize_type: Type of quantization ('dynamic', 'float16', 'int8')
            
        Returns:
            Path to saved TFLite model
        """
        print("\n" + "="*80)
        print(f"CONVERTING TO TFLITE (quantize={quantize}, type={quantize_type})")
        print("="*80)
        
        # Create converter
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        
        # Apply optimizations based on quantization type
        if quantize:
            if quantize_type == 'dynamic':
                # Dynamic range quantization (weights only)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                output_name = 'model_quantized_dynamic.tflite'
                print("Applying dynamic range quantization (weights only)...")
                
            elif quantize_type == 'float16':
                # Float16 quantization
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.target_spec.supported_types = [tf.float16]
                output_name = 'model_quantized_float16.tflite'
                print("Applying float16 quantization...")
                
            elif quantize_type == 'int8':
                # Full integer quantization (requires representative dataset)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.uint8
                converter.inference_output_type = tf.uint8
                output_name = 'model_quantized_int8.tflite'
                print("Applying int8 quantization...")
                print("WARNING: Int8 quantization requires representative dataset for best results")
            else:
                raise ValueError(f"Unknown quantization type: {quantize_type}")
        else:
            output_name = 'model.tflite'
            print("Converting without quantization...")
        
        # Convert
        try:
            tflite_model = converter.convert()
        except Exception as e:
            print(f"Error during conversion: {e}")
            print("Trying with experimental features...")
            converter.experimental_new_converter = True
            tflite_model = converter.convert()
        
        # Save model
        output_path = self.output_dir / output_name
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        # Print statistics
        original_size = self.model_path.stat().st_size / (1024 * 1024)
        tflite_size = len(tflite_model) / (1024 * 1024)
        compression_ratio = original_size / tflite_size if tflite_size > 0 else 0
        
        print(f"\nConversion complete!")
        print(f"  Original model size: {original_size:.2f} MB")
        print(f"  TFLite model size: {tflite_size:.2f} MB")
        print(f"  Compression ratio: {compression_ratio:.2f}x")
        print(f"  Saved to: {output_path}")
        
        return output_path
    
    def convert_all_variants(self):
        """
        Convert model to all TFLite variants.
        
        Returns:
            Dictionary of variant names to file paths
        """
        variants = {}
        
        # Standard conversion
        print("\n1. Standard TFLite conversion")
        variants['standard'] = self.convert_to_tflite(quantize=False)
        
        # Dynamic quantization
        print("\n2. Dynamic quantization")
        variants['dynamic'] = self.convert_to_tflite(quantize=True, quantize_type='dynamic')
        
        # Float16 quantization
        print("\n3. Float16 quantization")
        variants['float16'] = self.convert_to_tflite(quantize=True, quantize_type='float16')
        
        # Int8 quantization (may need representative dataset)
        try:
            print("\n4. Int8 quantization")
            variants['int8'] = self.convert_to_tflite(quantize=True, quantize_type='int8')
        except Exception as e:
            print(f"Int8 quantization failed: {e}")
            print("This is normal if no representative dataset is provided")
        
        return variants
    
    def benchmark_tflite_model(self, tflite_path, num_runs=100):
        """
        Benchmark TFLite model inference time.
        
        Args:
            tflite_path: Path to TFLite model
            num_runs: Number of inference runs for averaging
            
        Returns:
            Average inference time in milliseconds
        """
        print(f"\nBenchmarking: {tflite_path}")
        
        # Load TFLite model
        interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
        
        # Get input and output details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        # Create random input
        input_shape = input_details[0]['shape']
        input_data = np.random.random_sample(input_shape).astype(np.float32)
        
        # Warm-up run
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
        # Benchmark
        import time
        times = []
        for _ in range(num_runs):
            start = time.time()
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            end = time.time()
            times.append((end - start) * 1000)  # Convert to ms
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        print(f"  Average inference time: {avg_time:.2f} ± {std_time:.2f} ms")
        print(f"  Min: {np.min(times):.2f} ms, Max: {np.max(times):.2f} ms")
        
        return avg_time
    
    def create_metadata(self, variants, label_dict=None):
        """
        Create metadata file for mobile app.
        
        Args:
            variants: Dictionary of model variants
            label_dict: Dictionary mapping class indices to labels
        """
        metadata = {
            'model_variants': {},
            'input_shape': self.model.input_shape[1:],
            'num_classes': self.model.output_shape[-1],
            'preprocessing': {
                'rescale': '1/255',
                'resize': list(self.model.input_shape[1:3])
            }
        }
        
        # Add variant information
        for variant_name, variant_path in variants.items():
            if variant_path and variant_path.exists():
                size_mb = variant_path.stat().st_size / (1024 * 1024)
                metadata['model_variants'][variant_name] = {
                    'filename': variant_path.name,
                    'size_mb': round(size_mb, 2)
                }
        
        # Add label mapping if provided
        if label_dict:
            metadata['labels'] = {str(v): k for k, v in label_dict.items()}
        
        # Save metadata
        metadata_path = self.output_dir / 'model_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\nMetadata saved to: {metadata_path}")
        return metadata_path


def main():
    """Command-line interface for model conversion."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Convert Keras models to TensorFlow Lite for mobile deployment'
    )
    parser.add_argument('model_path', type=str, help='Path to Keras model (.h5)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: same as model)')
    parser.add_argument('--quantize', type=str, choices=['none', 'dynamic', 'float16', 'int8', 'all'],
                        default='all', help='Quantization type')
    parser.add_argument('--benchmark', action='store_true',
                        help='Benchmark converted models')
    
    args = parser.parse_args()
    
    # Create converter
    converter = ModelConverter(args.model_path, args.output_dir)
    
    # Convert based on quantization option
    if args.quantize == 'all':
        print("\nConverting all variants...")
        variants = converter.convert_all_variants()
    elif args.quantize == 'none':
        variants = {'standard': converter.convert_to_tflite(quantize=False)}
    else:
        variants = {args.quantize: converter.convert_to_tflite(quantize=True, quantize_type=args.quantize)}
    
    # Benchmark if requested
    if args.benchmark:
        print("\n" + "="*80)
        print("BENCHMARKING MODELS")
        print("="*80)
        for variant_name, variant_path in variants.items():
            if variant_path and variant_path.exists():
                converter.benchmark_tflite_model(variant_path)
    
    # Create metadata
    converter.create_metadata(variants)
    
    print("\n" + "="*80)
    print("CONVERSION COMPLETE")
    print("="*80)
    print(f"Models saved to: {converter.output_dir}")


if __name__ == "__main__":
    main()

