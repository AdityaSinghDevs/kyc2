"""
FastAPI OCR Endpoint Test Script
Tests the /api/v1/kyc/ocr endpoint

Prerequisites:
    - FastAPI server running on http://localhost:8000
    - Start server: python -m uvicorn api.api:app --host 0.0.0.0 --port 8000

Usage:
    python test_ocr_api.py
"""

import requests
import json
import sys
from pathlib import Path
from datetime import datetime

print("=" * 70)
print("🌐 FastAPI OCR Endpoint Test")
print("=" * 70)

# Configuration
API_BASE_URL = "http://localhost:8000"
API_ENDPOINT = f"{API_BASE_URL}/api/v1/kyc/ocr"
HEALTH_ENDPOINT = f"{API_BASE_URL}/api/v1/ml/health"
IMAGE_PATH = Path("./data/id/id1.png")

# Test 1: Check if image exists
print("\n[1/4] Checking test image...")
if not IMAGE_PATH.exists():
    print(f"❌ ERROR: Test image not found at {IMAGE_PATH}")
    print(f"   Please ensure the file exists: {IMAGE_PATH.absolute()}")
    sys.exit(1)

print(f"✅ Found test image: {IMAGE_PATH}")

# Test 2: Check if server is running
print("\n[2/4] Checking if FastAPI server is running...")
try:
    response = requests.get(HEALTH_ENDPOINT, timeout=5)
    if response.status_code == 200:
        health_data = response.json()
        print(f"✅ Server is running!")
        print(f"   Status: {health_data.get('status', 'unknown')}")
        
        models = health_data.get('models', {})
        if models:
            print(f"   Models loaded:")
            for model, status in models.items():
                print(f"     - {model}: {status}")
    else:
        print(f"⚠️  Server responded with status {response.status_code}")
except requests.exceptions.ConnectionError:
    print(f"❌ ERROR: Cannot connect to server at {API_BASE_URL}")
    print("\n💡 Please start the FastAPI server first:")
    print("   python -m uvicorn api.api:app --host 0.0.0.0 --port 8000")
    sys.exit(1)
except Exception as e:
    print(f"❌ ERROR checking server: {e}")
    sys.exit(1)

# Test 3: Upload and process image
print("\n[3/4] Sending OCR request to API...")
print(f"   Endpoint: {API_ENDPOINT}")
print("-" * 70)

try:
    start_time = datetime.now()
    
    # Prepare multipart form data
    with open(IMAGE_PATH, 'rb') as f:
        files = {
            'id_document': (IMAGE_PATH.name, f, 'image/png')
        }
        
        # Send request
        response = requests.post(
            API_ENDPOINT,
            files=files,
            timeout=30
        )
    
    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds()
    
    print(f"\n✅ Request completed in {processing_time:.2f}s")
    print(f"   HTTP Status: {response.status_code}")
    
except requests.exceptions.Timeout:
    print("❌ ERROR: Request timed out (>30s)")
    sys.exit(1)
except Exception as e:
    print(f"❌ ERROR during request: {e}")
    sys.exit(1)

# Test 4: Parse and display response
print("\n[4/4] Parsing API response...")
print("-" * 70)

if response.status_code != 200:
    print(f"❌ ERROR: Server returned status {response.status_code}")
    print(f"   Response: {response.text[:500]}")
    sys.exit(1)

try:
    result = response.json()
except json.JSONDecodeError:
    print("❌ ERROR: Invalid JSON response")
    print(f"   Response: {response.text[:500]}")
    sys.exit(1)

# Display Results
print("\n" + "=" * 70)
print("📊 API RESPONSE")
print("=" * 70)

# Check if it's an error response
if "error" in result:
    print(f"❌ API Error: {result.get('error')}")
    if "details" in result:
        print(f"   Details: {result.get('details')}")
    sys.exit(1)

# OCR Data
ocr_data = result.get("ocr_data", {})
if not ocr_data:
    print("⚠️  No OCR data in response")
    print(f"Raw response: {json.dumps(result, indent=2)}")
    sys.exit(1)

print(f"\n📄 Document Type: {ocr_data.get('document_type', 'UNKNOWN').upper()}")
print(f"📈 Overall Confidence: {ocr_data.get('confidence', 0):.1%}")

print("\n📝 Extracted Fields:")
print("-" * 70)

# Core fields with emojis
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
for field_key, field_label in core_fields.items():
    value = ocr_data.get(field_key)
    if value:
        print(f"  {field_label}: {value}")
        found_fields += 1

# Additional fields
additional_fields = {}
for key, value in ocr_data.items():
    if key not in core_fields and key not in ["document_type", "confidence", "extracted_text", "field_confidence_scores", "mrz_data"]:
        if value:
            additional_fields[key] = value

if additional_fields:
    print("\n📋 Additional Fields:")
    print("-" * 70)
    for key, value in additional_fields.items():
        print(f"  {key.replace('_', ' ').title()}: {value}")

# MRZ data
if ocr_data.get("mrz_data"):
    mrz = ocr_data["mrz_data"]
    if mrz.get("valid"):
        print("\n🔖 MRZ Data:")
        print("-" * 70)
        print(f"  ✅ Valid: Yes")
        for key in ["surname", "given_names", "passport_number", "nationality"]:
            if mrz.get(key):
                print(f"  {key.replace('_', ' ').title()}: {mrz[key]}")

# Field confidence scores
if ocr_data.get("field_confidence_scores"):
    print("\n📊 Confidence Scores:")
    print("-" * 70)
    for field, score in ocr_data["field_confidence_scores"].items():
        if score > 0:
            bar = "█" * int(score * 20)
            print(f"  {field.replace('_', ' ').title():20s} {score:.1%} {bar}")

# Processing metadata
print("\n⏱️  Performance:")
print("-" * 70)
print(f"  API Response Time: {processing_time:.2f}s")
if "processing_time_ms" in result:
    print(f"  Server Processing: {result['processing_time_ms']}ms")

# Summary
print("\n" + "=" * 70)
print("📊 TEST SUMMARY")
print("=" * 70)
print(f"  Endpoint: {API_ENDPOINT}")
print(f"  HTTP Status: {response.status_code}")
print(f"  Fields Extracted: {found_fields}/{len(core_fields)}")
print(f"  Response Time: {processing_time:.2f}s")
print(f"  Overall Confidence: {ocr_data.get('confidence', 0):.1%}")

# Status determination
if response.status_code == 200 and found_fields >= 4 and ocr_data.get('confidence', 0) >= 0.5:
    status = "✅ EXCELLENT"
    color = "\033[92m"  # Green
elif response.status_code == 200 and found_fields >= 3:
    status = "⚠️  GOOD"
    color = "\033[93m"  # Yellow
else:
    status = "❌ NEEDS REVIEW"
    color = "\033[91m"  # Red

reset_color = "\033[0m"
print(f"\n  Status: {color}{status}{reset_color}")

# Save response
output_file = Path("test_ocr_api_response.json")
try:
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Full response saved to: {output_file}")
except Exception as e:
    print(f"\n⚠️  Could not save response: {e}")

print("\n" + "=" * 70)

# Final verdict
if response.status_code == 200 and found_fields >= 3:
    print("✅ API TEST PASSED: OCR endpoint working!")
    print("\n💡 Next steps:")
    print("   1. Test face verification endpoint")
    print("   2. Test with more ID types")
    print("   3. Load test the API")
    print("   4. Deploy to production")
    sys.exit(0)
else:
    print("⚠️  API TEST INCOMPLETE")
    print("\n💡 Troubleshooting:")
    print("   1. Check server logs for errors")
    print("   2. Verify image quality")
    print("   3. Check logs/ocr_extractor.log")
    sys.exit(1)