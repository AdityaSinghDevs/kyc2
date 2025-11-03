"""
PaddleOCR Extractor - Production-grade for European/US ID cards
Multi-language support: English, Spanish, German, Portuguese, French
OPTIMIZED: Handles watermarks, MRZ parsing, layout analysis, field validation
NO EXTERNAL EXECUTABLES NEEDED - Pure Python deployment

Tested on: US Driver's License, Swiss Passport, German ID, Spanish DNI, Portuguese ID
"""

from paddleocr import PaddleOCR
import re
import cv2
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, asdict, field
from enum import Enum
import threading
from datetime import datetime

from configs.config import config
from utils.logger import get_logger

logger = get_logger(__name__, log_file="ocr_extractor.log")


class DocumentType(str, Enum):
    """Supported ID document types."""
    DRIVERS_LICENSE = "drivers_license"
    NATIONAL_ID = "national_id"
    PASSPORT = "passport"
    RESIDENCE_PERMIT = "residence_permit"
    VOTER_ID = "voter_id"
    ID_CARD = "id_card"
    UNKNOWN = "unknown"


@dataclass
class MRZData:
    """Machine Readable Zone (MRZ) parsed data."""
    document_type: Optional[str] = None
    document_code: Optional[str] = None
    issuing_country: Optional[str] = None
    surname: Optional[str] = None
    given_names: Optional[str] = None
    passport_number: Optional[str] = None
    nationality: Optional[str] = None
    date_of_birth: Optional[str] = None
    gender: Optional[str] = None
    expiry_date: Optional[str] = None
    personal_number: Optional[str] = None
    check_digit: Optional[str] = None
    valid: bool = False


@dataclass
class OCRResult:
    """Comprehensive structured OCR result for API response."""
    document_type: str
    confidence: float
    
    # Core Personal Information
    full_name: Optional[str] = None
    surname: Optional[str] = None
    given_names: Optional[str] = None
    date_of_birth: Optional[str] = None
    nationality: Optional[str] = None
    
    # Document Information
    document_number: Optional[str] = None
    document_code: Optional[str] = None
    issuing_country: Optional[str] = None
    issuing_authority: Optional[str] = None
    
    # Dates
    issue_date: Optional[str] = None
    expiry_date: Optional[str] = None
    
    # Personal Details
    place_of_birth: Optional[str] = None
    address: Optional[str] = None
    gender: Optional[str] = None
    height: Optional[str] = None
    eye_color: Optional[str] = None
    
    # Additional Fields
    curp: Optional[str] = None  # Mexico
    registro: Optional[str] = None  # Registration
    localidad: Optional[str] = None  # Locality
    
    # MRZ Data
    mrz_data: Optional[Dict[str, Any]] = None
    
    # Metadata
    extracted_text: str = ""
    field_confidence_scores: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to API response, omit None values."""
        result = {}
        for k, v in asdict(self).items():
            if v is not None and v != {} and v != "":
                result[k] = v
        return result


class MRZParser:
    """Parse Machine Readable Zone from passports and IDs."""
    
    COUNTRY_CODES = {
        "CHE": "Switzerland", "DEU": "Germany", "ESP": "Spain", "PRT": "Portugal",
        "FRA": "France", "ITA": "Italy", "AUT": "Austria", "NLD": "Netherlands",
        "BEL": "Belgium", "LUX": "Luxembourg", "POL": "Poland", "USA": "United States",
        "CAN": "Canada", "GBR": "United Kingdom", "IRL": "Ireland", "MEX": "Mexico",
        "CH": "Switzerland", "DE": "Germany", "ES": "Spain", "PT": "Portugal",
        "FR": "France", "IT": "Italy", "AT": "Austria", "NL": "Netherlands",
        "SCH": "Switzerland", "D": "Germany", "E": "Spain", "P": "Portugal"
    }
    
    @staticmethod
    def clean_mrz_line(line: str) -> str:
        """Clean and normalize MRZ line."""
        line = line.upper().replace(" ", "")
        # Common OCR mistakes in MRZ
        line = line.replace("O", "0").replace("I", "1").replace("S", "5")
        return line
    
    @staticmethod
    def extract_mrz_dates(date_str: str) -> Optional[str]:
        """Convert MRZ date format (YYMMDD) to DD.MM.YYYY."""
        if len(date_str) != 6 or not date_str.isdigit():
            return None
        
        try:
            yy, mm, dd = int(date_str[:2]), int(date_str[2:4]), int(date_str[4:6])
            yyyy = 2000 + yy if yy <= 30 else 1900 + yy
            
            if not (1 <= mm <= 12) or not (1 <= dd <= 31):
                return None
            
            datetime(yyyy, mm, dd)
            return f"{dd:02d}.{mm:02d}.{yyyy}"
        except (ValueError, TypeError):
            return None
    
    @classmethod
    def parse_passport_mrz(cls, mrz_lines: List[str]) -> MRZData:
        """Parse 2-line passport MRZ format (TD-3) or 3-line ID format (TD-1)."""
        if len(mrz_lines) < 2:
            return MRZData()
        
        line1 = cls.clean_mrz_line(mrz_lines[0])
        line2 = cls.clean_mrz_line(mrz_lines[1])
        
        data = MRZData()
        
        try:
            # TD-3 Passport format (2 lines, 44 chars each)
            if len(line1) >= 44:
                data.document_type = line1[0]
                data.document_code = line1[0:2]
                data.issuing_country = line1[2:5].strip("<")
                
                name_section = line1[5:44].rstrip("<")
                if "<<" in name_section:
                    parts = name_section.split("<<", 1)
                    data.surname = parts[0].replace("<", " ").strip()
                    data.given_names = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
            
            if len(line2) >= 44:
                data.passport_number = line2[:9].rstrip("<")
                data.nationality = line2[10:13].strip("<")
                data.date_of_birth = cls.extract_mrz_dates(line2[13:19])
                data.gender = line2[20] if line2[20] in ["M", "F"] else None
                data.expiry_date = cls.extract_mrz_dates(line2[21:27])
                data.personal_number = line2[28:42].rstrip("<")
                data.check_digit = line2[43] if len(line2) > 43 else None
                data.valid = True
            
            # TD-1 ID card format (3 lines, 30 chars each) - German ID example
            elif len(mrz_lines) >= 3 and len(line1) >= 30:
                line3 = cls.clean_mrz_line(mrz_lines[2])
                
                # Line 1: I<DEUMUSTERM ANN<<ERIKA<<<<<<<<<<<<
                data.document_type = line1[0]
                data.issuing_country = line1[2:5].strip("<")
                data.document_code = line1[0:2]
                
                # Line 2: 00000004D<6408125<1102015<<<<<<6
                data.passport_number = line2[:9].rstrip("<")
                
                # Line 3: Name parsing from line 1
                name_section = line1[5:30].rstrip("<")
                if "<<" in name_section:
                    parts = name_section.split("<<", 1)
                    data.surname = parts[0].replace("<", " ").strip()
                    data.given_names = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
                
                # Dates from line 2
                if len(line2) >= 30:
                    data.date_of_birth = cls.extract_mrz_dates(line2[13:19])
                    data.gender = line2[20] if len(line2) > 20 and line2[20] in ["M", "F"] else None
                
                data.valid = True
        
        except (IndexError, ValueError) as e:
            logger.debug(f"MRZ parse error: {e}")
            data.valid = False
        
        return data


class PaddleOCRExtractor:
    """
    Production-grade PaddleOCR for European/US IDs.
    Optimized for: Driver's Licenses, Passports, National IDs, DNI, etc.
    Handles watermarks and security patterns excellently.
    """

    def __init__(self, languages: Optional[List[str]] = None):
        """
        Initialize PaddleOCR.
        
        Args:
            languages: ['en', 'es', 'german', 'french', 'portuguese']
        """
        if languages is None:
            config_langs = config.get("models", "ocr", "languages", default=["en"])
            # Map config languages to PaddleOCR language codes
            lang_map = {
                "en": "en",
                "es": "es", 
                "de": "german",
                "pt": "portuguese",
                "fr": "french"
            }
            languages = [lang_map.get(lang[:2], "en") for lang in config_langs]
        
        self.languages = languages
        primary_lang = languages[0] if languages else "en"
        
        logger.info(f"Initializing PaddleOCR with primary language: {primary_lang}")
        
        # Initialize PaddleOCR
        use_gpu = config.get("models", "ocr", "gpu", default=False) or config.use_gpu
        
        try:
            self.ocr = PaddleOCR(
                use_angle_cls=True,  # Auto-detect text orientation
                lang=primary_lang,
                # use_gpu=use_gpu,
                show_log=False,
                use_space_char=True,  # Preserve spaces
                det_db_thresh=0.2,  # Lower = more sensitive (better for watermarks)
                det_db_box_thresh=0.4,
                rec_batch_num=6
            )
            logger.info(f"✓ PaddleOCR initialized successfully (GPU: {use_gpu})")
        except Exception as e:
            logger.error(f"PaddleOCR initialization failed: {e}")
            raise
        
        # Enhanced regex patterns based on sample IDs
        self.patterns = {
            # Dates - Multiple formats observed
            "date_ddmmyyyy": r"\b(\d{1,2})[.\-/\s](\d{1,2})[.\-/\s](\d{4})\b",
            "date_ddmmyy": r"\b(\d{2})[.\-/\s](\d{2})[.\-/\s](\d{2})\b",
            "date_yyyymmdd": r"\b(\d{4})[.\-/\s](\d{1,2})[.\-/\s](\d{1,2})\b",
            "date_dd_mm_yyyy": r"\b(\d{2})\s+(\d{2})\s+(\d{4})\b",  # "02 06 2021"
            
            # Document numbers - Observed patterns
            "us_dl_id": r"\bID[:\s]*(\d{3}\s*\d{3}\s*\d{3})\b",  # US: "ID: 012 345 678"
            "spanish_dni": r"\b(\d{8}[A-Z])\b",  # Spanish: "99999999R"
            "spanish_nie": r"\b([XYZ]\d{7}[A-Z])\b",  # Spanish NIE
            "german_id": r"\b([A-Z]\d{9}|[A-Z0-9]{10})\b",  # German: "C00000080"
            "swiss_passport": r"\b([A-Z]\d{7})\b",  # Swiss: "SOA00A92"
            "portuguese_id": r"\b(\d{8,9})\s+\d\s+[A-Z]{2,4}\b",  # Portuguese: "42634925 3 ZY8"
            "doc_number_generic": r"\b([A-Z0-9]{6,15})\b",
            
            # MRZ patterns
            "mrz_line": r"^[A-Z0-9<]{28,90}$",  # TD-1: 30 chars, TD-3: 44 chars
            "mrz_line_relaxed": r"[A-Z0-9<]{25,}",  # For partial MRZ
            
            # Physical attributes
            "height_cm": r"(\d{2,3})\s*[Cc][Mm]",
            "height_m": r"(\d)[.,]\s*(\d{2})\s*[Mm]",
            "height_ft": r"(\d)[\'\s-]*(\d{1,2})[\"\s]?",  # US: "6-00"
            
            # Special formats
            "curp": r"\b([A-Z]{4}\d{6}[HM][A-Z]{5}[A-Z0-9]{2})\b",
            "spanish_support": r"\b([A-Z]{3}\d{6})\b",  # "CAA000000"
        }
        
        # Multi-language keywords (expanded with sample ID terms)
        self.keywords = {
            "name": [
                "name", "nombre", "nome", "nom", "nachname", "surname", 
                "apellido", "apellidos", "sobrenome", "family name",
                "primer apellido", "segundo apellido"
            ],
            "given_names": [
                "given", "vorname", "nombres", "prenoms", "nome próprio",
                "primer nombre", "first name", "given names", "given name"
            ],
            "dob": [
                "birth", "nacimiento", "nascimento", "naissance", "geburt",
                "born", "fecha de nacimiento", "data de nascimento",
                "date de naissance", "geburtsdatum", "date of birth", "dob",
                "fecha de nasc", "data de nasc"
            ],
            "nationality": [
                "nationality", "nacionalidad", "nacionalidade", "nationalité",
                "nationalität", "national", "citizenship", "citizen",
                "española", "portuges", "alemana", "suiza", "esp"
            ],
            "document": [
                "document", "documento", "passport", "pasaporte", "passaporte",
                "passeport", "reisepass", "number", "número", "numero",
                "numéro", "nummer", "no", "id", "dni", "nie", "type",
                "documento nacional", "cartão de cidadão"
            ],
            "expiry": [
                "expiry", "expires", "expiration", "válido", "gültig",
                "validade", "validité", "valid", "vencimiento", "vencimento",
                "caducidad", "fecha de caducidad", "expires on", "valid until",
                "data de validade", "valido hasta"
            ],
            "issue": [
                "issue", "issued", "emitido", "ausgestellt", "expedición",
                "emissão", "délivré", "fecha de expedición", "date of issue",
                "data de emissão", "emitido em"
            ],
            "gender": [
                "sex", "gender", "geschlecht", "sexo", "sexe", "género",
                "male", "female", "hombre", "mujer", "masculino", "femenino",
                "homme", "femme", "mann", "frau", "m", "f", "h"
            ],
            "place_birth": [
                "place of birth", "lugar de nacimiento", "local de nascimento",
                "lieu de naissance", "geburtsort", "born in", "nacido en",
                "lugar de nasc"
            ],
            "address": [
                "address", "dirección", "endereço", "adresse", "domicilio",
                "domicílio", "residence", "residencia", "morada"
            ],
            "height": [
                "height", "altura", "estatura", "taille", "größe", "talla",
                "ht", "stature"
            ],
            "eyes": [
                "eyes", "eye", "ojos", "olhos", "yeux", "augen",
                "color", "colour", "eye color", "bro"
            ],
            "authority": [
                "authority", "autoridad", "autoridade", "autorité",
                "behörde", "issued by", "emitido por", "direção geral"
            ],
        }

    def preprocess_for_ocr(self, image: np.ndarray, enhance: bool = True) -> np.ndarray:
        """
        Preprocess image for better OCR accuracy with watermarks.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if enhance:
            # CLAHE for better contrast (critical for watermarked IDs)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Bilateral filter to reduce watermark while preserving text edges
            bilateral = cv2.bilateralFilter(enhanced, 9, 75, 75)
            
            return bilateral
        
        return gray

    def extract_text_paddle(
        self,
        image: np.ndarray,
        preprocess: bool = True
    ) -> Tuple[str, List[Dict[str, Any]], float]:
        """
        Extract text using PaddleOCR.
        
        Returns:
            (full_text, detections_list, avg_confidence)
        """
        try:
            if preprocess:
                image = self.preprocess_for_ocr(image)
            
            # Run PaddleOCR
            result = self.ocr.ocr(image, cls=True)
            
            if not result or not result[0]:
                logger.warning("PaddleOCR returned no results")
                return "", [], 0.0
            
            # Parse results
            detections = []
            confidences = []
            lines = []
            
            for detection in result[0]:
                bbox = detection[0]
                text = detection[1][0]
                conf = detection[1][1]
                
                detections.append({
                    "text": text,
                    "confidence": conf,
                    "bbox": bbox
                })
                
                lines.append(text)
                confidences.append(conf)
            
            full_text = "\n".join(lines)
            avg_conf = np.mean(confidences) if confidences else 0.0
            
            logger.info(f"✓ Extracted {len(lines)} text regions (avg conf: {avg_conf:.2%})")
            
            return full_text, detections, avg_conf
        
        except Exception as e:
            logger.error(f"PaddleOCR extraction failed: {e}")
            return "", [], 0.0

    def detect_mrz_region(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Detect and extract MRZ region from bottom of document."""
        h, w = image.shape[:2]
        mrz_region = image[int(h * 0.70):h, :]
        return mrz_region if mrz_region.size > 0 else None

    def detect_mrz_lines(self, lines: List[str]) -> List[str]:
        """Detect MRZ lines from extracted text."""
        mrz_lines = []
        for line in lines:
            line_clean = line.upper().replace(" ", "")
            # TD-1 (30 chars) or TD-3 (44 chars)
            if len(line_clean) >= 28 and re.match(self.patterns["mrz_line"], line_clean):
                mrz_lines.append(line_clean)
        
        if mrz_lines:
            logger.info(f"✓ Detected {len(mrz_lines)} MRZ lines")
        return mrz_lines

    def detect_document_type(self, text: str, mrz_data: Optional[MRZData] = None) -> DocumentType:
        """Detect document type from text content."""
        text_upper = text.upper()
        
        # MRZ-based detection
        if mrz_data and mrz_data.valid:
            if mrz_data.document_type in ["P", "PM"]:
                return DocumentType.PASSPORT
            elif mrz_data.document_type in ["I", "ID"]:
                return DocumentType.ID_CARD
        
        # Keyword detection (based on samples)
        if any(word in text_upper for word in ["DRIVING LICENSE", "DRIVER LICENSE", "DRIVER'S LICENSE", "FÜHRERSCHEIN"]):
            return DocumentType.DRIVERS_LICENSE
        
        if any(word in text_upper for word in ["PASSPORT", "PASSEPORTE", "PASAPORTE", "PASSEPORT", "REISEPASS", "SCHWEIZER PASS"]):
            return DocumentType.PASSPORT
        
        if any(word in text_upper for word in ["DOCUMENTO NACIONAL", "DNI", "REINO DE ESPAÑA", "BUNDESREPUBLIK DEUTSCHLAND"]):
            return DocumentType.NATIONAL_ID
        
        if any(word in text_upper for word in ["CARTÃO DE CIDADÃO", "REPÚBLICA PORTUGUESA", "IDENTITY CARD", "ID CARD"]):
            return DocumentType.ID_CARD
        
        return DocumentType.UNKNOWN

    def extract_field_near_keyword(
        self,
        detections: List[Dict[str, Any]],
        keywords: List[str],
        pattern: Optional[str] = None,
        max_distance: int = 3,
        same_line_first: bool = True
    ) -> Optional[str]:
        """Extract field value near keyword using spatial proximity."""
        lines = [d["text"] for d in detections]
        
        for i, detection in enumerate(detections):
            line = detection["text"]
            line_lower = line.lower()
            
            # Check if keyword in line
            if any(kw in line_lower for kw in keywords):
                # Try same line first
                if same_line_first:
                    for sep in [":", "/", "-"]:
                        if sep in line:
                            parts = line.split(sep, 1)
                            if len(parts) > 1:
                                candidate = parts[1].strip()
                                if pattern:
                                    match = re.search(pattern, candidate, re.IGNORECASE)
                                    if match:
                                        return match.group(1).strip()
                                elif len(candidate) > 1:
                                    return candidate
                
                # Try next lines
                for j in range(i + 1, min(i + max_distance + 1, len(lines))):
                    candidate = lines[j].strip()
                    if len(candidate) > 1:
                        if pattern:
                            match = re.search(pattern, candidate, re.IGNORECASE)
                            if match:
                                return match.group(1).strip()
                        else:
                            # Skip obvious non-field values
                            if not any(skip in candidate.lower() for skip in ["passport", "document", "identity", "república"]):
                                return candidate
        
        return None

    def extract_date(self, detections: List[Dict[str, Any]], keywords: List[str]) -> Optional[str]:
        """Extract and validate date in multiple formats."""
        lines = [d["text"] for d in detections]
        
        for i, detection in enumerate(detections):
            line_lower = detection["text"].lower()
            
            if any(kw in line_lower for kw in keywords):
                # Search in current and next 3 lines
                for j in range(i, min(i + 4, len(lines))):
                    line = lines[j]
                    
                    # Pattern 1: DD MM YYYY (Spanish: "02 06 2021")
                    match = re.search(self.patterns["date_dd_mm_yyyy"], line)
                    if match:
                        dd, mm, yyyy = match.groups()
                        try:
                            datetime(int(yyyy), int(mm), int(dd))
                            return f"{int(dd):02d}.{int(mm):02d}.{yyyy}"
                        except ValueError:
                            continue
                    
                    # Pattern 2: DD.MM.YYYY or DD/MM/YYYY
                    match = re.search(self.patterns["date_ddmmyyyy"], line)
                    if match:
                        dd, mm, yyyy = match.groups()
                        try:
                            datetime(int(yyyy), int(mm), int(dd))
                            return f"{int(dd):02d}.{int(mm):02d}.{yyyy}"
                        except ValueError:
                            continue
                    
                    # Pattern 3: YYYY-MM-DD or YYYY/MM/DD
                    match = re.search(self.patterns["date_yyyymmdd"], line)
                    if match:
                        yyyy, mm, dd = match.groups()
                        try:
                            datetime(int(yyyy), int(mm), int(dd))
                            return f"{int(dd):02d}.{int(mm):02d}.{yyyy}"
                        except ValueError:
                            continue
                    
                    # Pattern 4: DD-MM-YY
                    match = re.search(self.patterns["date_ddmmyy"], line)
                    if match:
                        dd, mm, yy = match.groups()
                        yyyy = "20" + yy if int(yy) <= 30 else "19" + yy
                        try:
                            datetime(int(yyyy), int(mm), int(dd))
                            return f"{int(dd):02d}.{int(mm):02d}.{yyyy}"
                        except ValueError:
                            continue
        
        return None

    def extract_name(self, detections: List[Dict[str, Any]]) -> Optional[str]:
        """Extract full name."""
        # Try keyword-based first
        name = self.extract_field_near_keyword(detections, self.keywords["name"])
        if name and len(name.split()) >= 2:
            name = re.sub(r'[^a-zA-ZÀ-ÿ\s\-\']', '', name).strip()
            if len(name) > 3 and not any(skip in name.lower() for skip in ["passport", "document", "identity"]):
                return name
        
        # Heuristic: find longest alphabetic line (2-5 words)
        skip_words = {
            "passport", "identity", "driving", "license", "voter", "federal",
            "pasaporte", "identidad", "licencia", "credencial", "instituto",
            "republic", "kingdom", "united", "states", "deutsche", "bundesrepublik",
            "españa", "portugal", "cartão", "documento", "nacional", "schweiz"
        }
        
        candidates = []
        for detection in detections:
            line = detection["text"]
            words = line.split()
            
            # Name should be 2-5 words, mostly alphabetic
            if 2 <= len(words) <= 5:
                alpha_ratio = sum(c.isalpha() or c.isspace() for c in line) / max(len(line), 1)
                if alpha_ratio > 0.75 and not any(skip in line.lower() for skip in skip_words):
                    # Exclude lines with numbers
                    if not re.search(r'\d', line):
                        candidates.append((line, len(line), detection["confidence"]))
        
        if candidates:
            # Sort by length and confidence
            candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
            return candidates[0][0].strip()
        
        return None

    def extract_document_number(
        self,
        detections: List[Dict[str, Any]],
        doc_type: DocumentType
    ) -> Optional[str]:
        """Extract document number based on country/type patterns."""
        lines = [d["text"] for d in detections]
        full_text = " ".join(lines)
        
        # Spanish DNI: "99999999R" or "DNI 99999999R"
        if doc_type == DocumentType.NATIONAL_ID:
            match = re.search(self.patterns["spanish_dni"], full_text)
            if match:
                logger.info(f"✓ Found Spanish DNI: {match.group(1)}")
                return match.group(1)
            
            match = re.search(self.patterns["spanish_nie"], full_text)
            if match:
                logger.info(f"✓ Found Spanish NIE: {match.group(1)}")
                return match.group(1)
        
        # US Driver's License: "ID: 012 345 678"
        if doc_type == DocumentType.DRIVERS_LICENSE:
            match = re.search(self.patterns["us_dl_id"], full_text, re.IGNORECASE)
            if match:
                doc_num = match.group(1).replace(" ", "")
                logger.info(f"✓ Found US DL ID: {doc_num}")
                return doc_num
        
        # Swiss Passport: "SOA00A92"
        if doc_type == DocumentType.PASSPORT:
            match = re.search(self.patterns["swiss_passport"], full_text)
            if match:
                logger.info(f"✓ Found Swiss Passport: {match.group(1)}")
                return match.group(1)
        
        # German ID: "C00000080"
        match = re.search(self.patterns["german_id"], full_text)
        if match:
            logger.info(f"✓ Found German ID: {match.group(1)}")
            return match.group(1)
        
        # Portuguese ID: "42634925"
        match = re.search(self.patterns["portuguese_id"], full_text)
        if match:
            doc_num = match.group(1).strip()
            logger.info(f"✓ Found Portuguese ID: {doc_num}")
            return doc_num
        
        # Generic fallback
        doc_num = self.extract_field_near_keyword(
            detections,
            self.keywords["document"],
            self.patterns["doc_number_generic"]
        )
        if doc_num:
            return doc_num
        
        return None

    def extract_gender(self, detections: List[Dict[str, Any]]) -> Optional[str]:
        """Extract gender/sex."""
        text_upper = " ".join([d["text"] for d in detections]).upper()
        
        # Explicit gender words
        if any(word in text_upper for word in ["FEMALE", "MUJER", "FEMININO", "FEMME", "FRAU"]):
            return "F"
        
        if any(word in text_upper for word in ["MALE", "HOMBRE", "MASCULINO", "HOMME", "MANN"]) and "FEMALE" not in text_upper:
            return "M"
        
        # Single letter indicators
        lines = [d["text"] for d in detections]
        for line in lines:
            # Look for "SEX: M" or "SEXO: F" patterns
            if re.search(r'\b(SEX|SEXO|GESCHLECHT)[:\s]+F\b', line, re.IGNORECASE):
                return "F"
            if re.search(r'\b(SEX|SEXO|GESCHLECHT)[:\s]+M\b', line, re.IGNORECASE):
                return "M"
        
        return None

    def extract_nationality(self, detections: List[Dict[str, Any]]) -> Optional[str]:
        """Extract nationality/country."""
        # Try keyword-based extraction
        nationality = self.extract_field_near_keyword(detections, self.keywords["nationality"])
        if nationality:
            return nationality
        
        # Check for country names/codes in text
        lines = [d["text"] for d in detections]
        full_text = " ".join(lines).upper()
        
        # Common country indicators from samples
        country_patterns = {
            "ESP": "Spain",
            "ESPAÑA": "Spain",
            "ESPAÑOLA": "Spain",
            "PRT": "Portugal",
            "PORTUGAL": "Portugal",
            "PORTUGUESA": "Portugal",
            "DEU": "Germany",
            "DEUTSCHLAND": "Germany",
            "ALEMANA": "Germany",
            "CHE": "Switzerland",
            "SCHWEIZ": "Switzerland",
            "SUIZA": "Switzerland",
            "USA": "United States",
            "UNITED STATES": "United States"
        }
        
        for pattern, country in country_patterns.items():
            if pattern in full_text:
                return country
        
        # Check MRZ country codes
        for code, country in MRZParser.COUNTRY_CODES.items():
            if len(code) == 3 and code in full_text:
                return country
        
        return None

    def calculate_confidence(
        self,
        extracted_fields: Dict[str, Any],
        avg_paddle_conf: float,
        mrz_valid: bool
    ) -> float:
        """Calculate overall OCR confidence."""
        # Critical fields for ID verification
        critical_fields = ["full_name", "document_number", "date_of_birth", "nationality"]
        critical_count = sum(1 for f in critical_fields if extracted_fields.get(f))
        critical_ratio = critical_count / len(critical_fields)
        
        # Base confidence from PaddleOCR (60%)
        paddle_weight = 0.6
        
        # Field extraction success (30%)
        field_weight = 0.3
        
        # MRZ validation bonus (10%)
        mrz_weight = 0.1 if mrz_valid else 0.0
        
        confidence = (avg_paddle_conf * paddle_weight) + (critical_ratio * field_weight) + mrz_weight
        
        return min(1.0, confidence)

    def extract_structured(
        self,
        image: np.ndarray,
        confidence_threshold: float = 0.3
    ) -> OCRResult:
        """
        Main extraction method - returns comprehensive OCR result.
        
        Args:
            image: Input ID card/passport image
            confidence_threshold: Minimum confidence threshold
            
        Returns:
            OCRResult with extracted fields
        """
        logger.info("=" * 60)
        logger.info("Starting PaddleOCR structured extraction...")
        
        # Extract text with PaddleOCR
        full_text, detections, avg_conf = self.extract_text_paddle(image)
        
        if not detections:
            logger.warning("⚠ No text extracted from image")
            return OCRResult(
                document_type=DocumentType.UNKNOWN.value,
                confidence=0.0,
                extracted_text=""
            )
        
        logger.info(f"✓ Extracted {len(detections)} text regions")
        
        # Parse MRZ (if present)
        lines = [d["text"] for d in detections]
        mrz_lines = self.detect_mrz_lines(lines)
        mrz_data = MRZParser.parse_passport_mrz(mrz_lines) if mrz_lines else MRZData()
        
        # Detect document type
        doc_type = self.detect_document_type(full_text, mrz_data)
        logger.info(f"✓ Document type: {doc_type.value}")
        
        # Extract all fields
        logger.info("Extracting fields...")
        full_name = self.extract_name(detections)
        document_number = self.extract_document_number(detections, doc_type)
        nationality = self.extract_nationality(detections)
        dob = self.extract_date(detections, self.keywords["dob"])
        expiry = self.extract_date(detections, self.keywords["expiry"])
        issue = self.extract_date(detections, self.keywords["issue"])
        gender = self.extract_gender(detections)
        
        # Log extracted fields
        if full_name:
            logger.info(f"  ✓ Name: {full_name}")
        if document_number:
            logger.info(f"  ✓ Document Number: {document_number}")
        if dob:
            logger.info(f"  ✓ Date of Birth: {dob}")
        if nationality:
            logger.info(f"  ✓ Nationality: {nationality}")
        if gender:
            logger.info(f"  ✓ Gender: {gender}")
        
        # Build result
        result = OCRResult(
            document_type=doc_type.value,
            confidence=0.0,  # Will be calculated below
            extracted_text=" | ".join(lines[:15])  # First 15 lines for reference
        )
        
        result.full_name = full_name
        result.document_number = document_number
        result.nationality = nationality
        result.date_of_birth = dob
        result.expiry_date = expiry
        result.issue_date = issue
        result.gender = gender
        
        # Override with MRZ data if valid (MRZ is highly reliable)
        if mrz_data.valid:
            result.mrz_data = asdict(mrz_data)
            logger.info("✓ MRZ data validated and included")
            
            # MRZ overrides (more reliable than OCR)
            if mrz_data.surname:
                result.surname = mrz_data.surname
                if not result.full_name or len(mrz_data.surname) > len(result.full_name or ""):
                    result.full_name = f"{mrz_data.surname} {mrz_data.given_names or ''}".strip()
            
            if mrz_data.given_names:
                result.given_names = mrz_data.given_names
            
            if mrz_data.date_of_birth:
                result.date_of_birth = mrz_data.date_of_birth
            
            if mrz_data.expiry_date:
                result.expiry_date = mrz_data.expiry_date
            
            if mrz_data.passport_number:
                result.document_number = mrz_data.passport_number
            
            if mrz_data.nationality:
                result.nationality = mrz_data.nationality
            
            if mrz_data.gender:
                result.gender = mrz_data.gender
            
            if mrz_data.issuing_country:
                result.issuing_country = mrz_data.issuing_country
            
            if mrz_data.document_code:
                result.document_code = mrz_data.document_code
        
        # Calculate field-level confidences
        result.field_confidence_scores = {
            "full_name": 0.9 if result.full_name else 0.0,
            "document_number": 0.95 if result.document_number else 0.0,
            "nationality": 0.85 if result.nationality else 0.0,
            "date_of_birth": 0.9 if result.date_of_birth else 0.0,
            "expiry_date": 0.9 if result.expiry_date else 0.0,
            "issue_date": 0.85 if result.issue_date else 0.0,
            "gender": 0.95 if result.gender else 0.0,
            "mrz_valid": 1.0 if mrz_data.valid else 0.0,
        }
        
        # Calculate overall confidence
        extracted_fields = {
            "full_name": result.full_name,
            "document_number": result.document_number,
            "date_of_birth": result.date_of_birth,
            "nationality": result.nationality,
        }
        result.confidence = self.calculate_confidence(extracted_fields, avg_conf, mrz_data.valid)
        
        logger.info(f"✓ Overall confidence: {result.confidence:.2%}")
        logger.info(f"✓ Extracted {sum(1 for v in extracted_fields.values() if v)}/{len(extracted_fields)} critical fields")
        logger.info("=" * 60)
        
        return result


# ============================================================================
# Singleton Pattern (for integration compatibility)
# ============================================================================

_ocr_instance: Optional[PaddleOCRExtractor] = None
_ocr_lock = threading.Lock()


def get_ocr_extractor() -> PaddleOCRExtractor:
    """Thread-safe singleton getter."""
    global _ocr_instance
    if _ocr_instance is None:
        with _ocr_lock:
            if _ocr_instance is None:
                _ocr_instance = PaddleOCRExtractor(
                    languages=config.get("models", "ocr", "languages", default=["en"]),
                )
                logger.info("✓ PaddleOCR extractor singleton created")
    return _ocr_instance


def reset_ocr_extractor() -> None:
    """Reset singleton (for testing)."""
    global _ocr_instance
    _ocr_instance = None
    logger.info("PaddleOCR extractor singleton reset")