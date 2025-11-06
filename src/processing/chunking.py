"""
Recursive chunking using LangChain with semantic awareness
"""
from typing import List, Dict, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
import json
from pathlib import Path
from tqdm import tqdm

from config.config import CHUNKING_CONFIG, PROCESSED_DATA_DIR


class SemanticChunker:
    """
    Create chunks from Unstructured elements using recursive splitting
    while maintaining semantic coherence
    """

    def __init__(self,
                 chunk_size: int = CHUNKING_CONFIG["chunk_size"],
                 chunk_overlap: int = CHUNKING_CONFIG["chunk_overlap"],
                 min_chunk_size: int = CHUNKING_CONFIG["min_chunk_size"]):
        """
        Initialize the chunker

        Args:
            chunk_size: Target size in tokens
            chunk_overlap: Overlap between chunks in tokens
            min_chunk_size: Minimum chunk size in tokens
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

        # Initialize tokenizer for accurate token counting
        self.encoding = tiktoken.get_encoding("cl100k_base")

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            encoding_name="cl100k_base",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=CHUNKING_CONFIG["separators"],
            keep_separator=True,
        )

    def _count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.encoding.encode(text))

    def _should_keep_element_whole(self, element: Dict) -> bool:
        """
        Determine if an element should be kept as a single chunk

        Args:
            element: Element dictionary from Unstructured

        Returns:
            True if element should not be split
        """
        element_type = element["type"]
        text = element["text"]
        token_count = self._count_tokens(text)

        # Keep tables whole if not too large
        if element_type in ["Table", "table"]:
            return token_count <= self.chunk_size * 1.5

        # Keep titles/headers with their following content
        if element_type in ["Title", "Header", "title", "header"]:
            return True

        # Keep lists together if reasonable
        if element_type in ["ListItem", "list-item", "BulletedText", "bulleted-text"]:
            return token_count <= self.chunk_size

        return False

    def chunk_elements(self, elements: List[Dict]) -> List[Dict]:
        """
        Create chunks from Unstructured elements

        Process:
        1. Group related elements (e.g., headers with content)
        2. For large elements, use recursive splitting
        3. Keep semantic units together (paragraphs, tables, lists)
        4. Maintain metadata and context

        Args:
            elements: List of element dictionaries from Unstructured

        Returns:
            List of chunk dictionaries with metadata
        """
        chunks = []
        current_section = "Unknown"
        current_header = ""

        i = 0
        while i < len(elements):
            element = elements[i]
            element_type = element["type"]
            text = element["text"].strip()

            if not text:
                i += 1
                continue

            # Update section tracking
            if element_type in ["Title", "Header", "title", "header"]:
                current_header = text
                section_name = element["metadata"].get("section_name", "Unknown")
                if section_name != "Unknown":
                    current_section = section_name

            # Check if element should be kept whole
            if self._should_keep_element_whole(element):
                token_count = self._count_tokens(text)

                # If still too large, we need to split it
                if token_count > self.chunk_size * 2:
                    sub_chunks = self._split_large_element(element, current_header)
                    chunks.extend(sub_chunks)
                else:
                    chunk = self._create_chunk(
                        text=text,
                        element=element,
                        section_name=current_section,
                        header=current_header,
                        chunk_index=len(chunks)
                    )
                    chunks.append(chunk)

                i += 1
                continue

            # For regular paragraphs, try to combine with adjacent paragraphs
            # if they're in the same section and would fit
            combined_text = text
            combined_elements = [element]
            j = i + 1

            while j < len(elements):
                next_element = elements[j]
                next_type = next_element["type"]
                next_text = next_element["text"].strip()

                # Stop if we hit a new section or different element type
                if next_type in ["Title", "Header", "title", "header"]:
                    break

                if next_type in ["Table", "table"]:
                    break

                # Check if combining would exceed chunk size
                potential_text = combined_text + "\n\n" + next_text
                if self._count_tokens(potential_text) > self.chunk_size:
                    break

                # Add to combination
                combined_text = potential_text
                combined_elements.append(next_element)
                j += 1

            # If combined text is still too large, split it
            if self._count_tokens(combined_text) > self.chunk_size:
                # Split the combined text
                text_chunks = self.text_splitter.split_text(combined_text)

                for chunk_text in text_chunks:
                    if self._count_tokens(chunk_text) >= self.min_chunk_size:
                        chunk = self._create_chunk(
                            text=chunk_text,
                            element=element,  # Use first element's metadata
                            section_name=current_section,
                            header=current_header,
                            chunk_index=len(chunks)
                        )
                        chunks.append(chunk)
            else:
                # Create single chunk from combined elements
                chunk = self._create_chunk(
                    text=combined_text,
                    element=element,
                    section_name=current_section,
                    header=current_header,
                    chunk_index=len(chunks),
                    num_elements=len(combined_elements)
                )
                chunks.append(chunk)

            i = j

        # Add total chunks count to each chunk
        for chunk in chunks:
            chunk["metadata"]["total_chunks"] = len(chunks)

        return chunks

    def _split_large_element(self, element: Dict, header: str) -> List[Dict]:
        """Split a large element (like a table) into smaller chunks"""
        text = element["text"]
        text_chunks = self.text_splitter.split_text(text)

        chunks = []
        for idx, chunk_text in enumerate(text_chunks):
            if self._count_tokens(chunk_text) >= self.min_chunk_size:
                chunk = self._create_chunk(
                    text=chunk_text,
                    element=element,
                    section_name=element["metadata"].get("section_name", "Unknown"),
                    header=header,
                    chunk_index=idx,
                    is_split_element=True
                )
                chunks.append(chunk)

        return chunks

    def _create_chunk(self, text: str, element: Dict, section_name: str,
                     header: str, chunk_index: int,
                     num_elements: int = 1,
                     is_split_element: bool = False) -> Dict:
        """Create a chunk dictionary with metadata"""

        # Preserve element metadata
        metadata = element["metadata"].copy()

        # Add chunking-specific metadata
        metadata.update({
            "chunk_index": chunk_index,
            "section_name": section_name if section_name != "Unknown" else element["metadata"].get("section_name", "Unknown"),
            "section_header": header,
            "element_type": element["type"],
            "num_elements_combined": num_elements,
            "is_split_element": is_split_element,
            "token_count": self._count_tokens(text),
        })

        chunk = {
            "chunk_id": f"{element['element_id']}_chunk_{chunk_index}",
            "text": text,
            "metadata": metadata
        }

        return chunk

    def process_filing_elements(self, elements: List[Dict],
                                accession_number: str) -> List[Dict]:
        """
        Process elements from a single filing

        Args:
            elements: List of elements from Unstructured
            accession_number: Filing identifier

        Returns:
            List of chunks
        """
        chunks = self.chunk_elements(elements)

        # Save chunks
        output_path = PROCESSED_DATA_DIR / f"{accession_number}_chunks.json"
        with open(output_path, 'w') as f:
            json.dump(chunks, f, indent=2)

        print(f"Created {len(chunks)} chunks for {accession_number}")

        return chunks

    def process_multiple_filings(self, processed_dir: Path = PROCESSED_DATA_DIR) -> Dict[str, List[Dict]]:
        """
        Process all element files in the processed directory

        Args:
            processed_dir: Directory containing processed element files

        Returns:
            Dictionary mapping accession numbers to chunks
        """
        element_files = list(processed_dir.glob("*_elements.json"))
        all_chunks = {}

        for element_file in tqdm(element_files, desc="Chunking filings"):
            # Extract accession number
            accession_number = element_file.stem.replace("_elements", "")

            # Check if already chunked
            chunk_file = processed_dir / f"{accession_number}_chunks.json"
            if chunk_file.exists():
                print(f"Loading existing chunks for {accession_number}")
                with open(chunk_file, 'r') as f:
                    chunks = json.load(f)
            else:
                # Load elements
                with open(element_file, 'r') as f:
                    elements = json.load(f)

                # Create chunks
                chunks = self.process_filing_elements(elements, accession_number)

            all_chunks[accession_number] = chunks

        # Save summary
        summary = {
            "total_filings": len(all_chunks),
            "total_chunks": sum(len(chunks) for chunks in all_chunks.values()),
            "avg_chunks_per_filing": sum(len(chunks) for chunks in all_chunks.values()) / len(all_chunks) if all_chunks else 0
        }

        summary_path = processed_dir / "chunking_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\nChunked {summary['total_filings']} filings into {summary['total_chunks']} chunks")
        print(f"Average chunks per filing: {summary['avg_chunks_per_filing']:.1f}")

        return all_chunks


def main():
    """Example usage"""
    chunker = SemanticChunker()

    # Process all element files
    all_chunks = chunker.process_multiple_filings()

    # Show example chunk
    if all_chunks:
        first_filing_chunks = list(all_chunks.values())[0]
        print(f"\nExample chunk:")
        print(json.dumps(first_filing_chunks[0], indent=2))


if __name__ == "__main__":
    main()
