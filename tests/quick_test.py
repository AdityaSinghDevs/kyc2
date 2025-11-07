"""
Quick PaddleOCR Test
Ultra-simple test script - just run it!

Usage:
    python quick_test.py
"""

import sys
from pathlib import Path
import logging
logging.basicConfig(level=logging.DEBUG)

print("\n🚀 Quick PaddleOCR Test\n")

# Check image
image_path = Path("data\id\id1.png")
if not image_path.exists():
    print(f"❌ Image not found: {image_path}")
    print("   Create the file or update the path in this script")
    sys.exit(1)

print(f"✅ Image: {image_path}")

# Import and test
try:
    import cv2
    from app.services.ocr_extractor import get_ocr_extractor
    
    print("✅ Imports OK")
    
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        print("❌ Could not load image")
        sys.exit(1)
    
    print(f"✅ Image loaded: {image.shape[1]}x{image.shape[0]}px")
    
    # Initialize OCR
    print("\n⏳ Initializing PaddleOCR (first run may download models)...")
    ocr = get_ocr_extractor()
    print("✅ PaddleOCR ready")
    
    # Extract
    print("\n⏳ Extracting text...")
    result = ocr.extract_structured(image)
    
    # Show results
    print("\n" + "="*60)
    print("📊 RESULTS")
    print("="*60)
    print(f"📄 Type: {result.document_type}")
    print(f"📈 Confidence: {result.confidence:.1%}")
    print(f"\n✨ Extracted Fields:")
    
    if result.full_name:
        print(f"   👤 Name: {result.full_name}")
    if result.document_number:
        print(f"   🆔 Number: {result.document_number}")
    if result.date_of_birth:
        print(f"   🎂 DOB: {result.date_of_birth}")
    if result.nationality:
        print(f"   🌍 Nationality: {result.nationality}")
    if result.gender:
        print(f"   ⚧ Gender: {result.gender}")
    
    fields_found = sum([
        bool(result.full_name),
        bool(result.document_number),
        bool(result.date_of_birth),
        bool(result.nationality)
    ])
    
    print(f"\n📊 Found {fields_found}/4 critical fields")
    
    if fields_found >= 3 and result.confidence >= 0.5:
        print("\n✅ TEST PASSED - PaddleOCR is working great! 🎉")
        sys.exit(0)
    elif fields_found >= 2:
        print("\n⚠️  TEST OK - Working but could be better")
        print("   Try with a clearer image or different ID type")
        sys.exit(0)
    else:
        print("\n❌ TEST FAILED - Not enough fields extracted")
        print("   Check if image is clear and ID is supported")
        sys.exit(1)

except ImportError as e:
    print(f"\n❌ Import Error: {e}")
    print("\n💡 Install dependencies:")
    print("   pip install paddlepaddle paddleocr opencv-python")
    sys.exit(1)

except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)