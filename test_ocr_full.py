"""
Full OCR extraction test with sample images
"""
import cv2
import sys
from pathlib import Path

print("=" * 60)
print("KYC OCR - Full Extraction Test")
print("=" * 60)

# Initialize OCR
print("\n[1/3] Initializing OCR extractor...")
try:
    from app.services.ocr_extractor import get_ocr_extractor
    ocr = get_ocr_extractor()
    print("✅ OCR extractor initialized successfully")
except Exception as e:
    print(f"❌ Failed to initialize OCR: {e}")
    sys.exit(1)

# Test with sample images
print("\n[2/3] Testing with sample images...")

test_images = [
    "data/id/sample_id.jpg",
    "data/realtime_photo/sample_selfie.jpg",
    "test_passport.jpg",
    "sample.jpg",
]

found_image = None
for path in test_images:
    if Path(path).exists():
        found_image = path
        print(f"✅ Found test image: {path}")
        break

if not found_image:
    print("⚠️  No test image found. Please provide a test ID image.")
    print("   Supported paths:")
    for p in test_images:
        print(f"   - {p}")
    
    # Create a simple test anyway
    print("\n✅ OCR extractor is ready to use!")
    print("\nUsage example:")
    print("""
    from app.services.ocr_extractor import get_ocr_extractor
    import cv2
    
    ocr = get_ocr_extractor()
    image = cv2.imread("your_id.jpg")
    result = ocr.extract_structured(image)
    
    print(f"Document Type: {result.document_type}")
    print(f"Name: {result.full_name}")
    print(f"DOB: {result.date_of_birth}")
    """)
    sys.exit(0)

# Extract from image
print(f"\n[3/3] Extracting data from {found_image}...")
try:
    image = cv2.imread(found_image)
    if image is None:
        print(f"❌ Failed to load image: {found_image}")
        sys.exit(1)
    
    print(f"   Image size: {image.shape[1]}x{image.shape[0]} pixels")
    
    result = ocr.extract_structured(image)
    
    print("\n" + "=" * 60)
    print("📄 EXTRACTION RESULTS")
    print("=" * 60)
    
    print(f"\n📋 Document Information:")
    print(f"   Type: {result.document_type}")
    print(f"   Confidence: {result.confidence:.1%}")
    
    if result.full_name:
        print(f"\n👤 Personal Information:")
        print(f"   Full Name: {result.full_name}")
        if result.surname:
            print(f"   Surname: {result.surname}")
        if result.given_names:
            print(f"   Given Names: {result.given_names}")
        if result.date_of_birth:
            print(f"   Date of Birth: {result.date_of_birth}")
        if result.gender:
            print(f"   Gender: {result.gender}")
        if result.nationality:
            print(f"   Nationality: {result.nationality}")
    
    if result.document_number:
        print(f"\n🆔 Document Details:")
        print(f"   Document Number: {result.document_number}")
        if result.issue_date:
            print(f"   Issue Date: {result.issue_date}")
        if result.expiry_date:
            print(f"   Expiry Date: {result.expiry_date}")
    
    if result.address:
        print(f"\n📍 Location:")
        print(f"   Address: {result.address}")
        if result.place_of_birth:
            print(f"   Place of Birth: {result.place_of_birth}")
    
    if result.mrz_data:
        print(f"\n✈️  MRZ Data (Machine Readable Zone):")
        print(f"   Valid: {result.mrz_data.get('valid', False)}")
        if result.mrz_data.get('valid'):
            print(f"   Issuing Country: {result.mrz_data.get('issuing_country', 'N/A')}")
            print(f"   Document Code: {result.mrz_data.get('document_code', 'N/A')}")
    
    print(f"\n📊 Field Confidence Scores:")
    for field, score in result.field_confidence_scores.items():
        if score > 0:
            print(f"   {field}: {score:.1%}")
    
    print("\n" + "=" * 60)
    print("✅ EXTRACTION COMPLETE!")
    print("=" * 60)
    
    # Show extracted text snippet
    if result.extracted_text:
        text_preview = result.extracted_text[:200]
        print(f"\n📝 Raw Text Preview (first 200 chars):")
        print(f"   {text_preview}...")
    
except Exception as e:
    print(f"\n❌ Extraction failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✅ Test completed successfully!")
print("\nNext steps:")
print("1. Test with your actual ID images")
print("2. Start the FastAPI server: python -m uvicorn api.api:app --reload")
print("3. Test the full API endpoint")