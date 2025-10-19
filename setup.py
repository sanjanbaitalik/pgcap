"""
Quick setup script for PGCap framework.
Run this to verify installation and setup.
"""

import subprocess
import sys
import os


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")


def check_python_version():
    """Check if Python version is compatible."""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Error: Python 3.8+ is required")
        return False
    
    print("✓ Python version is compatible")
    return True


def install_dependencies():
    """Install required dependencies."""
    print_header("Installing Dependencies")
    
    print("Installing packages from requirements.txt...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ])
        print("\n✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error installing dependencies: {e}")
        return False


def install_spacy_model():
    """Install spaCy English model."""
    print_header("Installing spaCy Model")
    
    print("Downloading en_core_web_sm...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "spacy", "download", "en_core_web_sm"
        ])
        print("\n✓ spaCy model installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error installing spaCy model: {e}")
        return False


def check_cuda():
    """Check CUDA availability."""
    print_header("Checking CUDA Support")
    
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        
        if cuda_available:
            print(f"✓ CUDA is available")
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  Device count: {torch.cuda.device_count()}")
            print(f"  Current device: {torch.cuda.current_device()}")
            print(f"  Device name: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠ CUDA is not available. Will use CPU (slower)")
        
        return True
    except ImportError:
        print("❌ PyTorch not installed yet")
        return False


def create_directories():
    """Create necessary directories."""
    print_header("Creating Directories")
    
    directories = [
        'data',
        'outputs',
        'checkpoints',
        'logs',
        'visualizations'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}/")
    
    return True


def verify_installation():
    """Verify that key modules can be imported."""
    print_header("Verifying Installation")
    
    modules_to_check = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('peft', 'PEFT'),
        ('spacy', 'spaCy'),
        ('PIL', 'Pillow'),
        ('pytorch_grad_cam', 'PyTorch Grad-CAM'),
    ]
    
    all_good = True
    for module_name, display_name in modules_to_check:
        try:
            __import__(module_name)
            print(f"✓ {display_name} is installed")
        except ImportError:
            print(f"❌ {display_name} is NOT installed")
            all_good = False
    
    return all_good


def test_framework():
    """Test basic framework functionality."""
    print_header("Testing Framework")
    
    try:
        print("Importing PGCap modules...")
        from pgcap_framework import (
            GroundednessScoreModule,
            ObjectTokenIdentifier,
            LoRARewriterModule
        )
        print("✓ Core modules imported successfully")
        
        print("\nTesting ObjectTokenIdentifier...")
        identifier = ObjectTokenIdentifier()
        test_caption = "A dog and cat sitting on a couch"
        objects = identifier.identify_object_nouns(test_caption)
        print(f"  Identified {len(objects)} object nouns: {objects}")
        print("✓ ObjectTokenIdentifier works")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return False


def print_next_steps():
    """Print next steps for the user."""
    print_header("Next Steps")
    
    print("Setup complete! Here's what you can do next:\n")
    
    print("1. Download COCO dataset:")
    print("   - Images: http://images.cocodataset.org/zips/train2014.zip")
    print("   - Images: http://images.cocodataset.org/zips/val2014.zip")
    print("   - Annotations: http://images.cocodataset.org/annotations/annotations_trainval2014.zip")
    print("   - Karpathy split: http://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip\n")
    
    print("2. Run a quick demo:")
    print("   python demo.py --image example.jpg --model demo\n")
    
    print("3. Train the model:")
    print("   python train_and_evaluate.py --train --coco_root ./data/coco/ ...\n")
    
    print("4. Evaluate the model:")
    print("   python train_and_evaluate.py --evaluate --eval_split test ...\n")
    
    print("5. Read the documentation:")
    print("   - README.md: User guide")
    print("   - IMPLEMENTATION_DOCS.md: Technical details\n")
    
    print("For more information, see README.md")


def main():
    """Main setup function."""
    print("\n" + "="*80)
    print("  PGCap Framework - Setup Script")
    print("  Post-hoc Grounding for Visually-Faithful Image Captioning")
    print("="*80)
    
    # Check Python version
    if not check_python_version():
        print("\nSetup aborted. Please upgrade Python.")
        return False
    
    # Install dependencies
    response = input("\nInstall dependencies from requirements.txt? (y/n): ")
    if response.lower() == 'y':
        if not install_dependencies():
            print("\nSetup failed. Please check errors above.")
            return False
    
    # Install spaCy model
    response = input("\nInstall spaCy English model? (y/n): ")
    if response.lower() == 'y':
        if not install_spacy_model():
            print("\nWarning: spaCy model installation failed.")
    
    # Check CUDA
    check_cuda()
    
    # Create directories
    create_directories()
    
    # Verify installation
    if not verify_installation():
        print("\n⚠ Warning: Some modules are not installed properly.")
        print("Please run: pip install -r requirements.txt")
    
    # Test framework
    response = input("\nTest framework functionality? (y/n): ")
    if response.lower() == 'y':
        if not test_framework():
            print("\n⚠ Warning: Framework test failed.")
    
    # Print next steps
    print_next_steps()
    
    print("\n" + "="*80)
    print("  Setup Complete!")
    print("="*80 + "\n")
    
    return True


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nUnexpected error during setup: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
