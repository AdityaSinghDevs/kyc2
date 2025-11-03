#!/bin/bash
# Setup script for PaddleOCR testing environment

set -e  # Exit on error

echo "============================================================"
echo "PaddleOCR Test Environment Setup"
echo "============================================================"
echo ""

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Helper functions
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_info() {
    echo -e "ℹ $1"
}

# Check Python version
echo "Checking Python version..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
    PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d'.' -f1)
    PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f2)
    
    if [ "$PYTHON_MAJOR" -ge 3 ] && [ "$PYTHON_MINOR" -ge 10 ]; then
        print_success "Python $PYTHON_VERSION detected"
    else
        print_error "Python 3.10+ required. Found: $PYTHON_VERSION"
        exit 1
    fi
else
    print_error "Python 3 not found"
    exit 1
fi

# Create test directories
echo ""
echo "Creating test directories..."
mkdir -p tests/data
mkdir -p tests/outputs
mkdir -p logs
print_success "Test directories created"

# Install dependencies
echo ""
echo "Installing dependencies..."
if command -v poetry &> /dev/null; then
    print_info "Using Poetry..."
    poetry install --no-root
    print_success "Dependencies installed via Poetry"
else
    print_warning "Poetry not found, using pip..."
    pip3 install -r requirements.txt 2>/dev/null || {
        print_info "requirements.txt not found, installing core dependencies..."
        pip3 install paddlepaddle paddleocr opencv-python numpy pydantic pydantic-settings \
                    pyyaml fastapi uvicorn python-multipart httpx pytest pytest-asyncio
    }
    print_success "Dependencies installed via pip"
fi

# Download PaddleOCR models
echo ""
echo "Initializing PaddleOCR (downloading models)..."
python3 -c "
from paddleocr import PaddleOCR
import sys

try:
    print('Downloading English model...')
    try:
    # New versions of PaddleOCR
        ocr = PaddleOCR(lang='en', device='cpu')
    except TypeError:
    # Older versions fallback
        ocr = PaddleOCR(lang='en', use_gpu=False, show_log=False)



    print('✓ English model ready')
    
    # Test extraction
    import numpy as np
    test_img = np.ones((100, 200, 3), dtype=np.uint8) * 255
    result = ocr.ocr(test_img)
    print('✓ PaddleOCR initialized successfully')
except Exception as e:
    print(f'✗ PaddleOCR initialization failed: {e}')
    sys.exit(1)
"

if [ $? -eq 0 ]; then
    print_success "PaddleOCR models downloaded and initialized"
else
    print_error "PaddleOCR initialization failed"
    exit 1
fi

# Create sample test images
echo ""
echo "Creating sample test images..."
python3 -c "
import cv2
import numpy as np
from pathlib import Path

data_dir = Path('tests/data')

# US Driver's License sample
img = np.ones((600, 800, 3), dtype=np.uint8) * 240
cv2.putText(img, 'DRIVING LICENSE', (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
cv2.putText(img, 'ID: 012 345 678', (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
cv2.putText(img, 'CLASS C', (600, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
cv2.putText(img, 'Name', (50, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
cv2.putText(img, 'NAME SURNAME', (50, 260), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
cv2.putText(img, 'Address', (50, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
cv2.putText(img, '123 MAIN STREET', (50, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
cv2.putText(img, 'CITY, 12345', (50, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
cv2.putText(img, 'Date of birth: 02/02/1985', (50, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
cv2.putText(img, 'Sex: M  Eyes: BRO  Ht: 6-00', (50, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
cv2.imwrite(str(data_dir / 'us_driver_license.jpg'), img)

# Selfie sample (face placeholder)
selfie = np.ones((600, 600, 3), dtype=np.uint8) * 250
cv2.circle(selfie, (300, 250), 150, (200, 200, 200), -1)  # Face
cv2.circle(selfie, (260, 220), 20, (100, 100, 100), -1)   # Left eye
cv2.circle(selfie, (340, 220), 20, (100, 100, 100), -1)   # Right eye
cv2.ellipse(selfie, (300, 280), (50, 30), 0, 0, 180, (100, 100, 100), 3)  # Smile
cv2.imwrite(str(data_dir / 'sample_selfie.jpg'), selfie)

print('✓ Sample images created')
"
print_success "Sample test images created in tests/data/"

# Test configuration
echo ""
echo "Testing configuration..."
python3 -c "
from configs.config import config
import sys

try:
    ocr_config = config.get('models', 'ocr', default={})
    print(f'✓ OCR Engine: {ocr_config.get(\"name\", \"paddleocr\")}')
    print(f'✓ Languages: {ocr_config.get(\"languages\", [])}')
    print(f'✓ GPU enabled: {config.use_gpu}')
except Exception as e:
    print(f'✗ Configuration error: {e}')
    sys.exit(1)
"

if [ $? -eq 0 ]; then
    print_success "Configuration validated"
else
    print_error "Configuration validation failed"
    exit 1
fi

# Run quick tests
echo ""
echo "Running quick validation tests..."
python3 quick_test_ocr.py --unit

if [ $? -eq 0 ]; then
    print_success "Quick tests passed"
else
    print_warning "Some quick tests failed (this is OK for initial setup)"
fi

# Summary
echo ""
echo "============================================================"
echo "Setup Complete!"
echo "============================================================"
echo ""
echo "Next steps:"
echo ""
echo "1. Start the FastAPI server:"
echo "   python -m uvicorn api.api:app --host 0.0.0.0 --port 8000 --reload"
echo ""
echo "2. Run quick tests:"
echo "   python quick_test_ocr.py"
echo ""
echo "3. Run full test suite:"
echo "   pytest tests/test_ocr_integration.py -v"
echo ""
echo "4. Test API endpoints:"
echo "   python quick_test_ocr.py --api"
echo ""
echo "5. Test with your own images:"
echo "   python quick_test_ocr.py --image path/to/id.jpg"
echo ""
echo "Sample images are available in: tests/data/"
echo "Logs will be written to: logs/"
echo ""
print_success "Ready to test! 🚀"