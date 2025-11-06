"""
Document processing using Unstructured.io to extract semantic elements
"""
from pathlib import Path
from typing import List, Dict, Optional
import json
from unstructured.partition.html import partition_html
from unstructured.partition.auto import partition
from unstructured.staging.base import elements_to_json
from tqdm import tqdm

from config.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


class DocumentProcessor:
    """Process SEC filings using Unstructured.io to extract semantic elements"""

    def __init__(self):
        self.processed_dir = PROCESSED_DATA_DIR
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def process_filing(self, file_path: Path,
                      filing_metadata: Optional[Dict] = None) -> List[Dict]:
        """
        Process a single SEC filing to extract semantic elements

        Args:
            file_path: Path to the filing document
            filing_metadata: Metadata about the filing (company, type, date, etc.)

        Returns:
            List of element dictionaries with content and metadata
        """
        print(f"Processing {file_path.name}")

        # Load filing metadata if not provided
        if filing_metadata is None:
            metadata_path = file_path.with_suffix('.json')
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    filing_metadata = json.load(f)
            else:
                filing_metadata = {}

        # Partition the document into semantic elements
        # Using HTML partition since SEC filings are typically HTML
        try:
            elements = partition_html(
                filename=str(file_path),
                include_page_breaks=True,
                include_metadata=True,
            )
        except Exception as e:
            print(f"Error with HTML partition, trying auto: {e}")
            elements = partition(
                filename=str(file_path),
                include_page_breaks=True,
                include_metadata=True,
            )

        # Convert elements to structured format
        structured_elements = []

        for idx, element in enumerate(elements):
            element_dict = {
                "element_id": f"{file_path.stem}_{idx}",
                "text": element.text,
                "type": element.category,  # paragraph, table, list-item, title, etc.
                "metadata": {
                    "element_index": idx,
                    "total_elements": len(elements),
                    # Unstructured metadata
                    "page_number": getattr(element.metadata, "page_number", None),
                    "filename": element.metadata.filename if hasattr(element.metadata, "filename") else None,
                    "file_directory": element.metadata.file_directory if hasattr(element.metadata, "file_directory") else None,
                    # Filing metadata from DataMule
                    "company_name": filing_metadata.get("company_name"),
                    "ticker": filing_metadata.get("ticker"),
                    "cik": filing_metadata.get("cik"),
                    "filing_type": filing_metadata.get("filing_type"),
                    "filing_date": filing_metadata.get("filing_date"),
                    "accession_number": filing_metadata.get("accession_number"),
                }
            }

            # Add text-specific metadata if available
            if hasattr(element.metadata, "text_as_html"):
                element_dict["metadata"]["html"] = element.metadata.text_as_html

            # Detect section information from element context
            section_info = self._detect_section(element.text, element.category)
            element_dict["metadata"].update(section_info)

            structured_elements.append(element_dict)

        return structured_elements

    def _detect_section(self, text: str, element_type: str) -> Dict:
        """
        Detect which section of the filing this element belongs to

        Args:
            text: Element text
            element_type: Type of element (title, paragraph, etc.)

        Returns:
            Dictionary with section information
        """
        section_info = {
            "section_name": "Unknown",
            "section_type": "other"
        }

        text_lower = text.lower()

        # Define section patterns
        section_patterns = {
            "risk_factors": [
                "risk factors", "risk factor", "risks related to", "risks and uncertainties"
            ],
            "business": [
                "business description", "our business", "description of business",
                "item 1. business", "item 1 business"
            ],
            "mda": [
                "management's discussion and analysis",
                "management discussion and analysis",
                "md&a"
            ],
            "financial_statements": [
                "financial statements", "consolidated financial statements",
                "consolidated balance sheet", "consolidated statements of income"
            ],
            "controls": [
                "internal control", "disclosure controls", "internal controls over financial reporting"
            ],
            "legal": [
                "legal proceedings", "legal matters"
            ],
            "cybersecurity": [
                "cybersecurity", "information security", "cyber security"
            ],
            "human_capital": [
                "human capital", "employees", "human resources"
            ],
            "governance": [
                "corporate governance", "board of directors"
            ],
            "executive_compensation": [
                "executive compensation", "compensation discussion"
            ],
        }

        # Check if this is a title/header element
        if element_type in ["Title", "Header"]:
            for section_type, patterns in section_patterns.items():
                for pattern in patterns:
                    if pattern in text_lower:
                        section_info["section_name"] = text
                        section_info["section_type"] = section_type
                        return section_info

        return section_info

    def process_multiple_filings(self, filing_list: Optional[List[Dict]] = None) -> Dict[str, List[Dict]]:
        """
        Process multiple SEC filings

        Args:
            filing_list: List of filing metadata dictionaries (from DataMule)
                        If None, process all files in RAW_DATA_DIR

        Returns:
            Dictionary mapping filing identifiers to their processed elements
        """
        if filing_list is None:
            # Find all HTML files in raw data directory
            html_files = list(RAW_DATA_DIR.glob("*.html"))
            filing_list = []
            for html_file in html_files:
                metadata_file = html_file.with_suffix('.json')
                if metadata_file.exists():
                    with open(metadata_file, 'r') as f:
                        filing_list.append(json.load(f))
                else:
                    filing_list.append({"file_path": str(html_file)})

        all_processed = {}

        for filing_info in tqdm(filing_list, desc="Processing filings"):
            file_path = Path(filing_info["file_path"])

            if not file_path.exists():
                print(f"File not found: {file_path}")
                continue

            try:
                # Process the filing
                elements = self.process_filing(file_path, filing_info)

                # Save processed elements
                accession_number = filing_info.get("accession_number",
                                                  file_path.stem)
                output_path = self.processed_dir / f"{accession_number}_elements.json"

                with open(output_path, 'w') as f:
                    json.dump(elements, f, indent=2)

                all_processed[accession_number] = elements

                print(f"Processed {len(elements)} elements from {file_path.name}")

            except Exception as e:
                print(f"Error processing {file_path.name}: {e}")
                continue

        # Save summary
        summary = {
            "total_filings": len(all_processed),
            "filings": list(all_processed.keys()),
            "total_elements": sum(len(elements) for elements in all_processed.values())
        }

        summary_path = self.processed_dir / "processing_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\nProcessed {summary['total_filings']} filings with {summary['total_elements']} total elements")

        return all_processed

    def get_processed_filings(self) -> List[Path]:
        """Get list of already processed filings"""
        return list(self.processed_dir.glob("*_elements.json"))

    def load_processed_filing(self, accession_number: str) -> Optional[List[Dict]]:
        """Load a previously processed filing"""
        file_path = self.processed_dir / f"{accession_number}_elements.json"
        if file_path.exists():
            with open(file_path, 'r') as f:
                return json.load(f)
        return None


def main():
    """Example usage"""
    processor = DocumentProcessor()

    # Process all downloaded filings
    processed_elements = processor.process_multiple_filings()

    print(f"\nProcessed {len(processed_elements)} filings")

    # Show example of first few elements from first filing
    if processed_elements:
        first_filing = list(processed_elements.values())[0]
        print(f"\nExample elements from first filing:")
        for element in first_filing[:3]:
            print(f"\nType: {element['type']}")
            print(f"Text: {element['text'][:200]}...")
            print(f"Section: {element['metadata'].get('section_name', 'Unknown')}")


if __name__ == "__main__":
    main()
