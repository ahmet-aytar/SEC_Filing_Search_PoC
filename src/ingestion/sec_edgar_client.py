"""
SEC EDGAR API client - Free alternative to DataMule
Uses SEC's official EDGAR API (no authentication required)
"""
import requests
import json
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import time
from tqdm import tqdm

from config.config import RAW_DATA_DIR, SEC_FILING_TYPES


class SECEdgarClient:
    """Client for SEC EDGAR API - free, no authentication needed"""

    BASE_URL = "https://data.sec.gov"

    def __init__(self):
        # SEC requires User-Agent header
        self.headers = {
            "User-Agent": "SEC Filing Analyzer research@example.com",
            "Accept-Encoding": "gzip, deflate"
        }

    def get_cik_from_ticker(self, ticker: str) -> Optional[str]:
        """Get CIK (company identifier) from ticker symbol"""
        # SEC ticker to CIK mapping
        url = f"{self.BASE_URL}/submissions/CIK{ticker}.json"

        # Try direct CIK lookup
        try:
            # First get the company tickers JSON
            tickers_url = "https://www.sec.gov/files/company_tickers.json"
            response = requests.get(tickers_url, headers=self.headers)

            if response.status_code == 200:
                data = response.json()
                for key, company in data.items():
                    if company.get('ticker', '').upper() == ticker.upper():
                        cik = str(company['cik_str']).zfill(10)
                        return cik
        except:
            pass

        return None

    def get_company_filings(self, cik: str, filing_types: List[str] = None,
                           start_date: Optional[str] = None,
                           end_date: Optional[str] = None,
                           limit: int = 100) -> List[Dict]:
        """Get filings for a company"""

        url = f"{self.BASE_URL}/submissions/CIK{cik}.json"

        response = requests.get(url, headers=self.headers)
        response.raise_for_status()
        time.sleep(0.1)  # Rate limiting

        data = response.json()

        company_name = data.get('name', 'Unknown')
        ticker = data.get('tickers', ['Unknown'])[0] if data.get('tickers') else 'Unknown'

        filings = []
        recent_filings = data.get('filings', {}).get('recent', {})

        if not recent_filings:
            return []

        # Process each filing
        accession_numbers = recent_filings.get('accessionNumber', [])
        filing_dates = recent_filings.get('filingDate', [])
        forms = recent_filings.get('form', [])
        primary_docs = recent_filings.get('primaryDocument', [])

        for i in range(len(accession_numbers)):
            form = forms[i]
            filing_date = filing_dates[i]

            # Filter by filing type
            if filing_types and form not in filing_types:
                continue

            # Filter by date
            if start_date and filing_date < start_date:
                continue
            if end_date and filing_date > end_date:
                continue

            filing_info = {
                'company_name': company_name,
                'ticker': ticker,
                'cik': cik,
                'accession_number': accession_numbers[i],
                'filing_type': form,
                'filing_date': filing_date,
                'primary_document': primary_docs[i] if i < len(primary_docs) else None
            }

            filings.append(filing_info)

            if len(filings) >= limit:
                break

        return filings

    def download_filing(self, filing_info: Dict, save_path: Optional[Path] = None) -> Path:
        """Download a specific filing"""

        accession = filing_info['accession_number'].replace('-', '')
        cik = filing_info['cik']
        primary_doc = filing_info.get('primary_document')

        # Try multiple URL formats
        urls_to_try = []

        if primary_doc:
            # New format: Archives/edgar/data/CIK/ACCESSION/file.htm
            urls_to_try.append(f"{self.BASE_URL}/Archives/edgar/data/{cik}/{accession}/{primary_doc}")
            # Old SEC website format
            urls_to_try.append(f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{primary_doc}")

        # Fallback: try index
        accession_with_dash = filing_info['accession_number']
        urls_to_try.append(f"{self.BASE_URL}/Archives/edgar/data/{cik}/{accession}/{accession_with_dash}-index.htm")
        urls_to_try.append(f"https://www.sec.gov/cgi-bin/viewer?action=view&cik={cik}&accession_number={accession_with_dash}&xbrl_type=v")

        last_error = None
        for url in urls_to_try:
            try:
                response = requests.get(url, headers=self.headers, timeout=30)
                response.raise_for_status()
                time.sleep(0.2)  # Rate limiting

                if save_path is None:
                    save_path = RAW_DATA_DIR / f"{accession}.html"

                save_path.parent.mkdir(parents=True, exist_ok=True)

                with open(save_path, 'wb') as f:
                    f.write(response.content)

                print(f"Successfully downloaded from: {url}")
                return save_path

            except Exception as e:
                last_error = e
                continue

        # If all failed, raise the last error
        raise last_error if last_error else Exception("All download attempts failed")

    def bulk_download_filings(self,
                             tickers: List[str],
                             filing_types: List[str] = None,
                             start_date: Optional[str] = None,
                             end_date: Optional[str] = None,
                             max_filings_per_company: int = 5) -> List[Dict]:
        """Download filings for multiple companies"""

        if filing_types is None:
            filing_types = SEC_FILING_TYPES

        downloaded_filings = []

        print(f"Downloading filings for: {tickers}")

        for ticker in tqdm(tickers, desc="Processing companies"):
            print(f"\nFetching CIK for {ticker}...")
            cik = self.get_cik_from_ticker(ticker)

            if not cik:
                print(f"Could not find CIK for {ticker}")
                continue

            print(f"Found CIK: {cik}")

            try:
                filings = self.get_company_filings(
                    cik=cik,
                    filing_types=filing_types,
                    start_date=start_date,
                    end_date=end_date,
                    limit=max_filings_per_company
                )

                print(f"Found {len(filings)} filings for {ticker}")

                for filing in tqdm(filings[:max_filings_per_company],
                                  desc=f"Downloading {ticker} filings",
                                  leave=False):
                    try:
                        file_path = self.download_filing(filing)

                        filing_info = {
                            **filing,
                            "file_path": str(file_path),
                            "downloaded_at": datetime.now().isoformat()
                        }

                        downloaded_filings.append(filing_info)

                        # Save metadata
                        metadata_path = file_path.with_suffix('.json')
                        with open(metadata_path, 'w') as f:
                            json.dump(filing_info, f, indent=2)

                        time.sleep(0.1)  # Rate limiting

                    except Exception as e:
                        print(f"Error downloading {filing['accession_number']}: {e}")
                        continue

            except Exception as e:
                print(f"Error fetching filings for {ticker}: {e}")
                continue

        # Save summary
        summary_path = RAW_DATA_DIR / "download_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(downloaded_filings, f, indent=2)

        print(f"\nDownloaded {len(downloaded_filings)} filings")
        print(f"Summary saved to {summary_path}")

        return downloaded_filings


def main():
    """Example usage"""
    client = SECEdgarClient()

    filings = client.bulk_download_filings(
        tickers=["AAPL"],
        filing_types=["10-K"],
        start_date="2023-01-01",
        max_filings_per_company=1
    )

    print(f"\nDownloaded {len(filings)} filings")


if __name__ == "__main__":
    main()
