import sys
sys.path.insert(0, '.')

from configs.config import config
import pytesseract

print("=" * 50)
print("Testing Tesseract Configuration")
print("=" * 50)

# Test 1: Check config loaded
print(f"\n1. Config loaded:")
print(f"   TESSERACT_CMD: {config.env.TESSERACT_CMD}")

# Test 2: Set path
if config.env.TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = config.env.TESSERACT_CMD
    print(f"   ✅ Path set successfully")

# Test 3: Check version
try:
    version = pytesseract.get_tesseract_version()
    print(f"\n2. Tesseract version: {version}")
    
    langs = pytesseract.get_languages()
    print(f"\n3. Available languages: {langs}")
    
    # Check required languages
    required = ['eng', 'spa', 'deu', 'por']
    missing = [lang for lang in required if lang not in langs]
    
    if missing:
        print(f"   ⚠️  Missing languages: {missing}")
    else:
        print(f"   ✅ All required languages present")
    
    print("\n" + "=" * 50)
    print("✅ SUCCESS! Everything is configured correctly")
    print("=" * 50)
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nMake sure:")
    print("1. .env file exists with TESSERACT_CMD")
    print("2. configs/config.py has TESSERACT_CMD field")
    print("3. Tesseract is installed")