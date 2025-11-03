"""
Simple OCR Test Script
Tests PaddleOCR extraction on sample ID image

Usage:
    python test_ocr.py
"""

import cv2
import json
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

print("=" * 70)
print("🧪 PaddleOCR Test Script")
print("=" * 70)

# Test 1: Check if image exists
print("\n[1/5] Checking test image...")
image_path = Path("./data/id/id1.png")

if not image_path.exists():
    print(f"❌ ERROR: Test image not found at {image_path}")
    print(f"   Please ensure the file exists: {image_path.absolute()}")
    sys.exit(1)

print(f"✅ Found test image: {image_path}")

# Test 2: Load image
print("\n[2/5] Loading image...")
try:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Failed to load image")
    h, w = image.shape[:2]
    print(f"✅ Image loaded successfully: {w}x{h} pixels")
except Exception as e:
    print(f"❌ ERROR loading image: {e}")
    sys.exit(1)

# Test 3: Import OCR extractor
print("\n[3/5] Importing OCR extractor...")
try:
    from app.services.ocr_extractor import get_ocr_extractor, OCRResult
    print("✅ OCR extractor imported successfully")
except ImportError as e:
    print(f"❌ ERROR importing OCR extractor: {e}")
    print("\n💡 Make sure you have installed dependencies:")
    print("   pip install paddlepaddle paddleocr")
    sys.exit(1)

# Test 4: Initialize OCR
print("\n[4/5] Initializing PaddleOCR (this may take a moment)...")
try:
    ocr_extractor = get_ocr_extractor()
    print("✅ PaddleOCR initialized successfully")
except Exception as e:
    print(f"❌ ERROR initializing PaddleOCR: {e}")
    print("\n💡 Troubleshooting:")
    print("   - Check internet connection (for model download)")
    print("   - Ensure paddlepaddle and paddleocr are installed")
    sys.exit(1)

# Test 5: Extract OCR data
print("\n[5/5] Extracting OCR data from ID...")
print("-" * 70)

try:
    start_time = datetime.now()
    
    # Run OCR extraction
    result: OCRResult = ocr_extractor.extract_structured(image)
    
    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds()
    
    print(f"\n✅ OCR extraction completed in {processing_time:.2f}s")
    
except Exception as e:
    print(f"❌ ERROR during OCR extraction: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Display Results
print("\n" + "=" * 70)
print("📊 EXTRACTION RESULTS")
print("=" * 70)

# Convert to dict and pretty print
result_dict = result.to_dict()

print(f"\n📄 Document Type: {result_dict.get('document_type', 'UNKNOWN').upper()}")
print(f"📈 Overall Confidence: {result_dict.get('confidence', 0):.1%}")

print("\n📝 Extracted Fields:")
print("-" * 70)

# Core fields
core_fields = {
    "full_name": "👤 Full Name",
    "document_number": "🆔 Document Number",
    "date_of_birth": "🎂 Date of Birth",
    "nationality": "🌍 Nationality",
    "gender": "⚧ Gender",
    "expiry_date": "📅 Expiry Date",
    "issue_date": "📅 Issue Date",
}

found_fields = 0
missing_fields = 0

for field_key, field_label in core_fields.items():
    value = result_dict.get(field_key)
    if value:
        print(f"  {field_label}: {value}")
        found_fields += 1
    else:
        missing_fields += 1

# Additional fields
additional_fields = [
    "surname", "given_names", "address", "place_of_birth", 
    "height", "eye_color", "issuing_country", "issuing_authority"
]

additional_found = []
for field in additional_fields:
    if field in result_dict and result_dict[field]:
        additional_found.append(f"{field.replace('_', ' ').title()}: {result_dict[field]}")

if additional_found:
    print("\n📋 Additional Fields:")
    print("-" * 70)
    for item in additional_found:
        print(f"  {item}")

# MRZ data
if result_dict.get("mrz_data"):
    print("\n🔖 MRZ Data (Machine Readable Zone):")
    print("-" * 70)
    mrz = result_dict["mrz_data"]
    if mrz.get("valid"):
        print(f"  ✅ MRZ Valid: Yes")
        for key in ["surname", "given_names", "passport_number", "nationality", 
                    "date_of_birth", "expiry_date", "gender", "issuing_country"]:
            if mrz.get(key):
                print(f"  {key.replace('_', ' ').title()}: {mrz[key]}")
    else:
        print(f"  ℹ️ MRZ Valid: No (not all IDs have MRZ)")

# Field confidence scores
if result_dict.get("field_confidence_scores"):
    print("\n📊 Field Confidence Scores:")
    print("-" * 70)
    for field, score in result_dict["field_confidence_scores"].items():
        if score > 0:
            bar = "█" * int(score * 20)
            print(f"  {field.replace('_', ' ').title():20s} {score:.1%} {bar}")

# Extracted text sample
if result_dict.get("extracted_text"):
    text_sample = result_dict["extracted_text"][:200]
    if len(result_dict["extracted_text"]) > 200:
        text_sample += "..."
    print(f"\n📄 Raw Text (first 200 chars):")
    print("-" * 70)
    print(f"  {text_sample}")

# Summary
print("\n" + "=" * 70)
print("📊 SUMMARY")
print("=" * 70)
print(f"  Fields Extracted: {found_fields}/{len(core_fields)}")
print(f"  Processing Time: {processing_time:.2f}s")
print(f"  Overall Confidence: {result_dict.get('confidence', 0):.1%}")

# Status determination
if found_fields >= 4 and result_dict.get('confidence', 0) >= 0.5:
    status = "✅ EXCELLENT"
    color = "\033[92m"  # Green
elif found_fields >= 3 and result_dict.get('confidence', 0) >= 0.3:
    status = "⚠️  GOOD"
    color = "\033[93m"  # Yellow
else:
    status = "❌ NEEDS REVIEW"
    color = "\033[91m"  # Red

reset_color = "\033[0m"
print(f"\n  Status: {color}{status}{reset_color}")

# Save results to JSON
output_file = Path("test_ocr_result.json")
try:
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Full results saved to: {output_file}")
except Exception as e:
    print(f"\n⚠️  Could not save results to file: {e}")

print("\n" + "=" * 70)

# Success/Failure
if found_fields >= 3:
    print("✅ TEST PASSED: OCR extraction working!")
    print("\n💡 Next steps:")
    print("   1. Try with more ID images")
    print("   2. Test FastAPI endpoint: python test_ocr_api.py")
    print("   3. Deploy to production")
    sys.exit(0)
else:
    print("⚠️  TEST INCOMPLETE: Few fields extracted")
    print("\n💡 Troubleshooting:")
    print("   1. Check if ID image is clear and well-lit")
    print("   2. Verify ID is in supported format")
    print("   3. Check logs/ocr_extractor.log for details")
    print("   4. Try adjusting detection_threshold in defaults.yaml")
    sys.exit(1)