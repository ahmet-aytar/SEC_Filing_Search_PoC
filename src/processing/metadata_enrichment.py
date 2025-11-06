"""
Metadata enrichment with prompt caching for topic_categories and disclosure_type
"""
import json
import anthropic
import os
from typing import Dict, List
from tqdm import tqdm
import time

# Metadata value definitions
TOPIC_CATEGORIES = [
    "corporate_governance",
    "risk_management", 
    "cybersecurity",
    "data_privacy",
    "financial_performance",
    "capital_allocation",
    "internal_controls",
    "human_resources",
    "supply_chain",
    "human_rights",
    "environmental_social",
    "political_activities",
    "legal_regulatory",
    "technology_innovation",
    "business_strategy",
    "acquisitions_divestitures"
]

DISCLOSURE_TYPES = [
    "risk_factor",
    "policy_description",
    "governance_structure",
    "financial_statement",
    "management_discussion",
    "legal_proceeding",
    "control_assessment",
    "forward_looking",
    "historical_performance",
    "regulatory_compliance",
    "remediation_plan",
    "incident_disclosure"
]

# System prompt for prompt caching (will be cached)
SYSTEM_PROMPT = f"""You are an expert SEC filing analyzer. Your task is to classify text chunks from SEC filings into metadata categories.

For each chunk, you must select:

1. **Topic Categories** (select exactly 1 from the list):
{', '.join(TOPIC_CATEGORIES)}

2. **Disclosure Type** (select exactly 1 from the list):
{', '.join(DISCLOSURE_TYPES)}

**Topic Category Definitions:**
- corporate_governance: board composition, director independence, shareholder rights
- risk_management: risk factors, enterprise risk, material risks
- cybersecurity: data security, incident response, threat management
- data_privacy: GDPR, CCPA, privacy policies, data protection
- financial_performance: revenue, earnings, financial metrics
- capital_allocation: dividends, buybacks, capital structure
- internal_controls: SOX compliance, material weaknesses, remediation
- human_resources: employee policies, engagement, compensation
- supply_chain: suppliers, sourcing, supply chain risk
- human_rights: labor standards, human rights due diligence
- environmental_social: ESG, sustainability, environmental impact
- political_activities: lobbying, political contributions, PACs
- legal_regulatory: litigation, regulatory compliance, enforcement
- technology_innovation: R&D, AI, machine learning, patents
- business_strategy: market positioning, competitive advantage
- acquisitions_divestitures: M&A activity, business combinations

**Disclosure Type Definitions:**
- risk_factor: Item 1A risk factors
- policy_description: formal policies and procedures
- governance_structure: organizational structure, committees
- financial_statement: balance sheet, income statement, cash flow
- management_discussion: MD&A narrative
- legal_proceeding: Item 3 litigation
- control_assessment: internal control evaluation
- forward_looking: future plans, projections, strategy
- historical_performance: past results, trends
- regulatory_compliance: compliance statements, certifications
- remediation_plan: corrective actions, improvement initiatives
- incident_disclosure: breaches, events, material incidents

Return ONLY a JSON object with this exact format:
{{
  "topic_category": "one_value_from_topic_list",
  "disclosure_type": "one_value_from_disclosure_list"
}}"""


class MetadataEnricher:
    """Enrich chunks with topic_category and disclosure_type metadata using prompt caching"""
    
    def __init__(self, api_key: str = None):
        """Initialize with Anthropic API key"""
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = "claude-sonnet-4-20250514"
        
    def enrich_chunk(self, chunk: Dict) -> Dict:
        """
        Enrich a single chunk with metadata using prompt caching
        
        Args:
            chunk: Chunk dictionary with text and metadata
            
        Returns:
            Enriched chunk with topic_category and disclosure_type
        """
        text = chunk.get("text", "")
        existing_metadata = chunk.get("metadata", {})
        
        # Create user message
        user_message = f"""Analyze this text chunk and classify it:

Filing: {existing_metadata.get('company_name', 'Unknown')} - {existing_metadata.get('filing_type', 'Unknown')}
Section: {existing_metadata.get('section_name', 'Unknown')}

Text:
{text[:2000]}

Provide the classification as JSON."""
        
        try:
            # Use prompt caching - system prompt will be cached
            message = self.client.messages.create(
                model=self.model,
                max_tokens=500,
                system=[
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"}  # Cache the system prompt
                    }
                ],
                messages=[
                    {
                        "role": "user",
                        "content": user_message
                    }
                ]
            )
            
            # Extract response
            response_text = message.content[0].text.strip()
            
            # Parse JSON
            # Remove markdown code blocks if present
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()
                
            metadata_result = json.loads(response_text)
            
            # Validate values
            topic = metadata_result.get("topic_category", "business_strategy")
            disclosure = metadata_result.get("disclosure_type", "management_discussion")
            
            if topic not in TOPIC_CATEGORIES:
                topic = "business_strategy"
            if disclosure not in DISCLOSURE_TYPES:
                disclosure = "management_discussion"
            
            # Add to chunk
            chunk["metadata"]["topic_category"] = topic
            chunk["metadata"]["disclosure_type"] = disclosure
            
            return chunk
            
        except Exception as e:
            print(f"  Error enriching chunk: {e}")
            # Default values on error
            chunk["metadata"]["topic_category"] = "business_strategy"
            chunk["metadata"]["disclosure_type"] = "management_discussion"
            return chunk
    
    def enrich_chunks_batch(self, chunks: List[Dict], batch_delay: float = 1.0) -> List[Dict]:
        """
        Enrich multiple chunks with rate limiting
        
        Args:
            chunks: List of chunks to enrich
            batch_delay: Delay between requests (seconds)
            
        Returns:
            List of enriched chunks
        """
        enriched_chunks = []
        
        print(f"Enriching {len(chunks)} chunks with metadata...")
        print("Using prompt caching to reduce costs")
        
        for i, chunk in enumerate(tqdm(chunks, desc="Enriching chunks")):
            enriched_chunk = self.enrich_chunk(chunk)
            enriched_chunks.append(enriched_chunk)
            
            # Rate limiting
            if i < len(chunks) - 1:
                time.sleep(batch_delay)
        
        # Print statistics
        topics = {}
        disclosures = {}
        for chunk in enriched_chunks:
            topic = chunk["metadata"].get("topic_category", "unknown")
            disclosure = chunk["metadata"].get("disclosure_type", "unknown")
            topics[topic] = topics.get(topic, 0) + 1
            disclosures[disclosure] = disclosures.get(disclosure, 0) + 1
        
        print("\nEnrichment Statistics:")
        print(f"\nTopic Categories:")
        for topic, count in sorted(topics.items(), key=lambda x: x[1], reverse=True):
            print(f"  {topic}: {count}")
        print(f"\nDisclosure Types:")
        for disclosure, count in sorted(disclosures.items(), key=lambda x: x[1], reverse=True):
            print(f"  {disclosure}: {count}")
        
        return enriched_chunks


def main():
    """Test enrichment"""
    from pathlib import Path
    
    # Load chunks
    chunks_file = Path("data/processed/all_chunks.json")
    with open(chunks_file) as f:
        chunks = json.load(f)
    
    print(f"Loaded {len(chunks)} chunks")
    
    # Test on first chunk
    enricher = MetadataEnricher()
    test_chunk = enricher.enrich_chunk(chunks[0])
    
    print("\nTest enrichment result:")
    print(f"Topic: {test_chunk['metadata']['topic_category']}")
    print(f"Disclosure: {test_chunk['metadata']['disclosure_type']}")


if __name__ == "__main__":
    main()
