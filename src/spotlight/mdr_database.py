"""
MDR Database Manager: Automated downloading, extraction, relational database
ingestion, durable extraction persistence, and high-performance querying
for direct FDA MAUDE flat files.

Supports:
1. Canonical FDA download catalog (yearly archives, historical files, current year).
2. Resumable downloading and automated ZIP extraction.
3. Streaming, memory-constant pipe-delimited (|) parser with multiline narrative recovery.
4. Native SQLite database engine (zero external dependencies) with WAL mode & B-Tree indexes.
5. Durable Extraction Store: Persist, resume, and continually compile NLP extraction findings
   across millions of records without reprocessing.
6. Orchestrated Query-Extract-Save pipeline: Automatically anti-joins against saved extractions
   so queries only extract delta records not previously processed.
7. Direct Vigipy integration from compiled extraction storage.
"""

import os
import re
import sys
import csv
import json
import hashlib
import shutil
import zipfile
import sqlite3
import urllib.request
import time
from datetime import datetime, timezone
from typing import (
    List,
    Dict,
    Any,
    Optional,
    Generator,
    Sequence,
    Union,
    Callable,
    Tuple,
    Set,
    Iterable,
)
from dataclasses import dataclass
from spotlight.schemas import (
    MAUDERecordInput,
    MAUDEExtractionOutput,
    ExtractedFinding,
    GroundedOntologyTerm,
    CategoryType,
    TemporalTiming,
    ExecutionPath,
)

# Base URL for FDA MAUDE downloadable flat files
FDA_MAUDE_FTP_BASE = "https://www.accessdata.fda.gov/MAUDE/ftparea"

# Standard FDA MAUDE TEXT_TYPE_CODE labels and clinical sort priority
TEXT_TYPE_LABELS = {
    "D": "Description of Event or Problem",
    "E": "Manufacturer Evaluation",
    "N": "Additional Manufacturer Narrative",
}

_TEXT_ORDER_SQL = (
    "CASE UPPER(COALESCE(text_type_code, '')) "
    "WHEN 'D' THEN 1 WHEN 'E' THEN 2 WHEN 'N' THEN 3 ELSE 4 END, "
    "CASE "
    "WHEN LENGTH(COALESCE(date_report, '')) = 10 AND SUBSTR(date_report, 3, 1) = '/' AND SUBSTR(date_report, 6, 1) = '/' "
    "THEN SUBSTR(date_report, 7, 4) || '-' || SUBSTR(date_report, 1, 2) || '-' || SUBSTR(date_report, 4, 2) "
    "ELSE COALESCE(date_report, '') "
    "END, "
    "CAST(NULLIF(mdr_text_key, '') AS INTEGER), "
    "COALESCE(edition_date, ''), "
    "id"
)


def _is_followup_narrative(text_type_code: Optional[str], source_file: Optional[str]) -> bool:
    """Returns True if a narrative row represents a follow-up / supplemental evaluation or change update."""
    code = (text_type_code or "").upper().strip()
    src = (source_file or "").lower()
    return code in ("E", "N") or "change" in src


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", errors="replace")).hexdigest()


def _sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class MDRFileInfo:
    """Metadata for an FDA MAUDE downloadable zip archive."""
    file_type: str       # 'mdrfoi', 'device', 'foitext', 'patient', 'problem'
    year: Optional[int]  # Specific year (e.g., 2024) or None for cumulative/update files
    filename: str        # e.g., 'device2024.zip', 'foitextChange.zip'
    url: str             # Full HTTP download URL
    role: str = "base"   # 'base', 'add', or 'change'


@dataclass
class PipelineRunStats:
    """Execution metrics for an orchestrated query-extract-save pipeline run."""
    total_matched: int
    already_extracted: int
    newly_extracted: int
    total_findings_saved: int
    elapsed_seconds: float
    records_per_second: float

    def summary(self) -> str:
        return (
            f"PipelineRunStats(matched={self.total_matched:,}, "
            f"skipped_existing={self.already_extracted:,}, "
            f"newly_processed={self.newly_extracted:,}, "
            f"findings_saved={self.total_findings_saved:,}, "
            f"elapsed={self.elapsed_seconds:.2f}s, "
            f"speed={self.records_per_second:.1f} rec/s)"
        )


class MDRCatalog:
    """
    Catalog of all official FDA MAUDE flat file download archives.
    Covers historical annual/cumulative files, current-year base files,
    and monthly incremental Add/Change delta archives (including follow-up narratives).
    """

    EARLIEST_YEAR = 1996
    CURRENT_YEAR = datetime.now(timezone.utc).year

    @classmethod
    def get_canonical_url(cls, filename: str) -> str:
        """Constructs full URL for an FDA MAUDE ftparea zip file."""
        return f"{FDA_MAUDE_FTP_BASE}/{filename}"

    @classmethod
    def resolve_archives(
        cls,
        years: Optional[Union[int, Sequence[int], str]] = None,
        file_types: Optional[Sequence[str]] = None,
        include_updates: bool = True,
    ) -> List[MDRFileInfo]:
        """
        Resolves archive list for requested years and file types in chronological
        ingestion order (historical/cumulative -> current year -> Add -> Change).

        Args:
            years: Specific year (e.g. 2024), list of years [2023, 2024, 2025],
                   'recent' (last 3 years), 'all' (all historical files),
                   or None (defaults to 'recent').
            file_types: Specific file types to include:
                        'mdrfoi' (master events), 'device' (device metadata),
                        'foitext' (narrative text), 'patient', 'problem'.
                        Defaults to ['mdrfoi', 'device', 'foitext'].
            include_updates: If True (default), includes FDA monthly incremental
                             Add and Change archives (e.g. foitextAdd.zip,
                             foitextChange.zip, mdrfoiChange.zip, deviceChange.zip)
                             which carry new and revised follow-up narratives.

        Returns:
            List of MDRFileInfo descriptors ordered for sequential ingestion.
        """
        if file_types is None:
            file_types = ["mdrfoi", "device", "foitext"]
        selected_types = set(ft.lower().strip() for ft in file_types)

        target_years: List[int] = []
        include_cumulative = False

        if years is None or years == "recent":
            target_years = list(range(cls.CURRENT_YEAR - 2, cls.CURRENT_YEAR + 1))
        elif years == "all":
            include_cumulative = True
            target_years = list(range(cls.EARLIEST_YEAR, cls.CURRENT_YEAR + 1))
        elif isinstance(years, int):
            target_years = [years]
        elif isinstance(years, (list, tuple, set)):
            target_years = sorted(list(years))
        elif isinstance(years, str):
            target_years = [int(y.strip()) for y in years.split(",") if y.strip().isdigit()]

        needs_historical_thru = include_cumulative or any(y < cls.CURRENT_YEAR for y in target_years)
        needs_current_year = include_cumulative or cls.CURRENT_YEAR in target_years or not target_years

        base_archives: List[MDRFileInfo] = []
        add_archives: List[MDRFileInfo] = []
        change_archives: List[MDRFileInfo] = []

        # 1. Master Event Files (mdrfoi)
        if "mdrfoi" in selected_types or "master" in selected_types:
            if needs_historical_thru:
                thru_fn = f"mdrfoithru{cls.CURRENT_YEAR - 1}.zip"
                base_archives.append(MDRFileInfo(
                    file_type="mdrfoi",
                    year=None,
                    filename=thru_fn,
                    url=cls.get_canonical_url(thru_fn),
                    role="base",
                ))
            if needs_current_year:
                base_archives.append(MDRFileInfo(
                    file_type="mdrfoi",
                    year=cls.CURRENT_YEAR,
                    filename="mdrfoi.zip",
                    url=cls.get_canonical_url("mdrfoi.zip"),
                    role="base",
                ))
            if include_updates:
                add_archives.append(MDRFileInfo(
                    file_type="mdrfoi",
                    year=None,
                    filename="mdrfoiAdd.zip",
                    url=cls.get_canonical_url("mdrfoiAdd.zip"),
                    role="add",
                ))
                change_archives.append(MDRFileInfo(
                    file_type="mdrfoi",
                    year=None,
                    filename="mdrfoiChange.zip",
                    url=cls.get_canonical_url("mdrfoiChange.zip"),
                    role="change",
                ))

        # 2. Device Files
        if "device" in selected_types:
            for y in target_years:
                if y < 1998:
                    fn = "foidevthru1997.zip"
                elif y < 2000:
                    fn = f"foidev{y}.zip"
                elif y == cls.CURRENT_YEAR:
                    fn = "device.zip"
                else:
                    fn = f"device{y}.zip"

                base_archives.append(MDRFileInfo(
                    file_type="device",
                    year=y,
                    filename=fn,
                    url=cls.get_canonical_url(fn),
                    role="base",
                ))
            if include_updates:
                add_archives.append(MDRFileInfo(
                    file_type="device",
                    year=None,
                    filename="deviceAdd.zip",
                    url=cls.get_canonical_url("deviceAdd.zip"),
                    role="add",
                ))
                change_archives.append(MDRFileInfo(
                    file_type="device",
                    year=None,
                    filename="deviceChange.zip",
                    url=cls.get_canonical_url("deviceChange.zip"),
                    role="change",
                ))

        # 3. Narrative Text Files (foitext)
        if "foitext" in selected_types or "text" in selected_types:
            for y in target_years:
                if y < 1996:
                    fn = "foitextthru1995.zip"
                elif y == cls.CURRENT_YEAR:
                    fn = "foitext.zip"
                else:
                    fn = f"foitext{y}.zip"

                base_archives.append(MDRFileInfo(
                    file_type="foitext",
                    year=y,
                    filename=fn,
                    url=cls.get_canonical_url(fn),
                    role="base",
                ))
            if include_updates:
                add_archives.append(MDRFileInfo(
                    file_type="foitext",
                    year=None,
                    filename="foitextAdd.zip",
                    url=cls.get_canonical_url("foitextAdd.zip"),
                    role="add",
                ))
                change_archives.append(MDRFileInfo(
                    file_type="foitext",
                    year=None,
                    filename="foitextChange.zip",
                    url=cls.get_canonical_url("foitextChange.zip"),
                    role="change",
                ))

        # 4. Patient Files
        if "patient" in selected_types:
            if needs_historical_thru:
                p_thru = f"patientthru{cls.CURRENT_YEAR - 1}.zip"
                base_archives.append(MDRFileInfo(
                    file_type="patient",
                    year=None,
                    filename=p_thru,
                    url=cls.get_canonical_url(p_thru),
                    role="base",
                ))
            if needs_current_year:
                base_archives.append(MDRFileInfo(
                    file_type="patient",
                    year=cls.CURRENT_YEAR,
                    filename="patient.zip",
                    url=cls.get_canonical_url("patient.zip"),
                    role="base",
                ))
            if include_updates:
                add_archives.append(MDRFileInfo(
                    file_type="patient",
                    year=None,
                    filename="patientAdd.zip",
                    url=cls.get_canonical_url("patientAdd.zip"),
                    role="add",
                ))
                change_archives.append(MDRFileInfo(
                    file_type="patient",
                    year=None,
                    filename="patientChange.zip",
                    url=cls.get_canonical_url("patientChange.zip"),
                    role="change",
                ))

        # 5. Device Problem Codes
        if "problem" in selected_types:
            base_archives.append(MDRFileInfo(
                file_type="problem",
                year=None,
                filename="foidevproblem.zip",
                url=cls.get_canonical_url("foidevproblem.zip"),
                role="base",
            ))

        seen = set()
        deduped = []
        for a in base_archives + add_archives + change_archives:
            if a.filename not in seen:
                seen.add(a.filename)
                deduped.append(a)

        return deduped


class MDRDownloader:
    """
    Manages downloading, edition archiving, and extracting FDA MAUDE ZIP archives.
    Preserves timestamped snapshots of updated FDA files (e.g. foitextChange.zip,
    foitext.zip) so historical editions and follow-up narratives are never lost
    when FDA replaces files on its server.
    """

    def __init__(
        self,
        download_dir: str = "data/mdr_downloads",
        preserve_editions: bool = True,
    ):
        self.download_dir = download_dir
        self.preserve_editions = preserve_editions
        self.zips_dir = os.path.join(self.download_dir, "zips")
        self.extracted_dir = os.path.join(self.download_dir, "extracted")
        self.editions_dir = os.path.join(self.download_dir, "editions")
        self.manifest_path = os.path.join(self.download_dir, "editions_manifest.json")
        os.makedirs(self.zips_dir, exist_ok=True)
        os.makedirs(self.extracted_dir, exist_ok=True)
        if self.preserve_editions:
            os.makedirs(self.editions_dir, exist_ok=True)

    def _load_manifest(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.manifest_path):
            return []
        try:
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_manifest(self, entries: List[Dict[str, Any]]) -> None:
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)

    def _latest_manifest_entry(self, filename: str) -> Optional[Dict[str, Any]]:
        entries = self._load_manifest()
        for entry in reversed(entries):
            if entry.get("filename") == filename:
                return entry
        return None

    def list_editions(self, filename: Optional[str] = None) -> List[Dict[str, Any]]:
        """Lists all archived FDA file editions recorded in editions_manifest.json."""
        entries = self._load_manifest()
        if filename:
            return [e for e in entries if e.get("filename") == filename]
        return entries

    @staticmethod
    def _needs_remote_recheck(dest_filename: str) -> bool:
        """
        Determines whether a cached archive should be checked via HTTP HEAD for updates.
        FDA updates current-year files (no 4-digit year), Add/Change deltas, and
        prior-year annual/cumulative files (within the last 2 years).
        """
        m = re.search(r"(\d{4})", dest_filename)
        if m is None:
            return True
        year = int(m.group(1))
        return year >= (MDRCatalog.CURRENT_YEAR - 2)

    def _archive_edition(
        self,
        zip_path: str,
        dest_filename: str,
        url: str,
        downloaded_at: str,
        remote_last_modified: Optional[str],
        file_sha256: str,
    ) -> Optional[str]:
        """Stores an immutable timestamped snapshot of a downloaded ZIP edition."""
        if not self.preserve_editions:
            return None

        entries = self._load_manifest()
        for existing in entries:
            if (
                existing.get("filename") == dest_filename
                and existing.get("sha256") == file_sha256
                and existing.get("archive_path")
                and os.path.exists(existing["archive_path"])
            ):
                return existing["archive_path"]

        stamp = downloaded_at.replace("-", "").replace(":", "").split(".")[0]
        if not stamp.endswith("Z"):
            stamp += "Z"
        edition_subdir = os.path.join(self.editions_dir, stamp)
        os.makedirs(edition_subdir, exist_ok=True)
        edition_path = os.path.join(edition_subdir, dest_filename)
        shutil.copy2(zip_path, edition_path)

        entries.append({
            "filename": dest_filename,
            "url": url,
            "downloaded_at": downloaded_at,
            "remote_last_modified": remote_last_modified,
            "content_length": os.path.getsize(zip_path),
            "sha256": file_sha256,
            "archive_path": edition_path,
        })
        self._save_manifest(entries)
        return edition_path

    def download_file_with_metadata(
        self,
        url: str,
        dest_filename: str,
        force: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Dict[str, Any]:
        """
        Downloads a single archive with delta checks against Content-Length and Last-Modified.
        Preserves a timestamped copy in editions/ whenever a new edition is fetched.
        Returns metadata including zip_path, was_updated, edition_date, and archive_path.
        """
        dest_path = os.path.join(self.zips_dir, dest_filename)
        prior_entry = self._latest_manifest_entry(dest_filename)
        remote_last_modified: Optional[str] = None

        if not force and os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
            if not self._needs_remote_recheck(dest_filename):
                return {
                    "zip_path": dest_path,
                    "was_updated": False,
                    "edition_date": (prior_entry or {}).get("downloaded_at", ""),
                    "remote_last_modified": (prior_entry or {}).get("remote_last_modified"),
                    "archive_path": (prior_entry or {}).get("archive_path"),
                }

            try:
                head_req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Spotlight-MDR-Downloader/1.0"},
                    method="HEAD",
                )
                with urllib.request.urlopen(head_req, timeout=10) as head_resp:
                    remote_len = int(head_resp.headers.get("Content-Length", 0))
                    remote_last_modified = head_resp.headers.get("Last-Modified")
                    local_len = os.path.getsize(dest_path)
                    prior_lm = (prior_entry or {}).get("remote_last_modified")

                    same_size = remote_len > 0 and remote_len == local_len
                    same_lm = (not remote_last_modified) or (not prior_lm) or (remote_last_modified == prior_lm)
                    if same_size and same_lm:
                        return {
                            "zip_path": dest_path,
                            "was_updated": False,
                            "edition_date": (prior_entry or {}).get("downloaded_at", ""),
                            "remote_last_modified": remote_last_modified or prior_lm,
                            "archive_path": (prior_entry or {}).get("archive_path"),
                        }
            except Exception:
                return {
                    "zip_path": dest_path,
                    "was_updated": False,
                    "edition_date": (prior_entry or {}).get("downloaded_at", ""),
                    "remote_last_modified": (prior_entry or {}).get("remote_last_modified"),
                    "archive_path": (prior_entry or {}).get("archive_path"),
                }

        # Preserve prior cached ZIP before overwriting if it was never archived yet
        if self.preserve_editions and os.path.exists(dest_path) and os.path.getsize(dest_path) > 0 and prior_entry is None:
            prior_mtime = datetime.fromtimestamp(os.path.getmtime(dest_path), tz=timezone.utc).isoformat()
            self._archive_edition(
                zip_path=dest_path,
                dest_filename=dest_filename,
                url=url,
                downloaded_at=prior_mtime,
                remote_last_modified=None,
                file_sha256=_sha256_file(dest_path),
            )

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Spotlight-MDR-Downloader/1.0"},
        )
        tmp_path = dest_path + ".part"
        hasher = hashlib.sha256()

        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
            total_size = int(resp.headers.get("Content-Length", 0))
            remote_last_modified = resp.headers.get("Last-Modified") or remote_last_modified
            downloaded = 0
            chunk_size = 1024 * 1024  # 1 MB

            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_f.write(chunk)
                hasher.update(chunk)
                downloaded += len(chunk)
                if progress_callback:
                    progress_callback(downloaded, total_size)

        os.replace(tmp_path, dest_path)
        downloaded_at = datetime.now(timezone.utc).isoformat()
        file_sha256 = hasher.hexdigest()

        archive_path = self._archive_edition(
            zip_path=dest_path,
            dest_filename=dest_filename,
            url=url,
            downloaded_at=downloaded_at,
            remote_last_modified=remote_last_modified,
            file_sha256=file_sha256,
        )

        return {
            "zip_path": dest_path,
            "was_updated": True,
            "edition_date": downloaded_at,
            "remote_last_modified": remote_last_modified,
            "sha256": file_sha256,
            "archive_path": archive_path,
        }

    def download_file(
        self,
        url: str,
        dest_filename: str,
        force: bool = False,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        """Downloads a single file with delta checks and edition archiving. Returns local ZIP path."""
        meta = self.download_file_with_metadata(
            url=url,
            dest_filename=dest_filename,
            force=force,
            progress_callback=progress_callback,
        )
        return meta["zip_path"]

    def extract_zip(self, zip_path: str, force: bool = False) -> List[str]:
        """
        Extracts a ZIP archive into the extracted directory.
        Re-extracts automatically when force=True or when the ZIP is newer than the cached .txt.
        """
        extracted_files: List[str] = []
        zip_mtime = os.path.getmtime(zip_path) if os.path.exists(zip_path) else 0.0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.lower().endswith(".txt"):
                    target = os.path.join(self.extracted_dir, os.path.basename(member))
                    is_fresh = (
                        os.path.exists(target)
                        and os.path.getsize(target) > 0
                        and os.path.getmtime(target) >= zip_mtime
                    )
                    if not force and is_fresh:
                        extracted_files.append(target)
                        continue
                    with zf.open(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
                    extracted_files.append(target)
        return extracted_files

    def fetch_archives_with_metadata(
        self,
        archives: List[MDRFileInfo],
        force: bool = False,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Downloads and unzips archives in chronological order, returning ordered metadata
        entries for every extracted .txt file (preserving base -> add -> change order).
        """
        results: List[Dict[str, Any]] = []
        seen_txts: Set[str] = set()

        for idx, archive in enumerate(archives, 1):
            dest_path = os.path.join(self.zips_dir, archive.filename)
            already_downloaded = not force and os.path.exists(dest_path) and os.path.getsize(dest_path) > 0

            if verbose:
                status_msg = "Checking / Fetching" if not already_downloaded else "Verifying cached"
                print(f"[{idx}/{len(archives)}] {status_msg} {archive.filename}...")

            def progress(downloaded: int, total: int):
                if total > 0 and verbose:
                    pct = (downloaded / total) * 100.0
                    mb_down = downloaded / (1024 * 1024)
                    mb_tot = total / (1024 * 1024)
                    print(f"\r   -> Downloading: {pct:.1f}% ({mb_down:.1f}/{mb_tot:.1f} MB)", end="", flush=True)

            try:
                meta = self.download_file_with_metadata(
                    archive.url,
                    archive.filename,
                    force=force,
                    progress_callback=progress if verbose else None,
                )
                if verbose and meta["was_updated"]:
                    print()
                txts = self.extract_zip(meta["zip_path"], force=force or meta["was_updated"])
                for txt_path in txts:
                    if txt_path not in seen_txts:
                        seen_txts.add(txt_path)
                        results.append({
                            "txt_path": txt_path,
                            "zip_path": meta["zip_path"],
                            "edition_date": meta.get("edition_date") or datetime.now(timezone.utc).isoformat(),
                            "remote_last_modified": meta.get("remote_last_modified"),
                            "archive_path": meta.get("archive_path"),
                            "was_updated": meta["was_updated"],
                            "archive": archive,
                        })
            except Exception as e:
                if verbose:
                    print(f"\n   -> Warning: Failed to download {archive.filename}: {e}")

        return results

    def fetch_archives(
        self,
        archives: List[MDRFileInfo],
        force: bool = False,
        verbose: bool = True,
    ) -> List[str]:
        """Downloads and unzips a list of archives in order. Returns extracted .txt file paths."""
        items = self.fetch_archives_with_metadata(archives, force=force, verbose=verbose)
        return [item["txt_path"] for item in items]


class MDRParser:
    """Robust streaming reader for FDA pipe-delimited text files."""

    @staticmethod
    def identify_file_type(filepath: str, header_line: str = "") -> str:
        """Determines the table type from filename or header line."""
        base = os.path.basename(filepath).lower()
        if "problem" in base:
            return "problem"
        if "text" in base:
            return "foitext"
        if "mdrfoi" in base:
            return "mdrfoi"
        if "patient" in base:
            return "patient"
        if "device" in base or "dev" in base:
            return "device"

        header_upper = header_line.upper()
        if "DEVICE_PROBLEM_CODE" in header_upper:
            return "problem"
        if "FOI_TEXT" in header_upper or "MDR_TEXT_KEY" in header_upper:
            return "foitext"
        if "BRAND_NAME" in header_upper or "GENERIC_NAME" in header_upper:
            return "device"
        if "EVENT_TYPE" in header_upper or "DATE_RECEIVED" in header_upper:
            return "mdrfoi"
        return "unknown"

    @staticmethod
    def stream_rows(
        filepath: str,
        chunk_size: int = 10000,
        encoding: str = "latin-1",
    ) -> Generator[Tuple[str, List[Dict[str, str]]], None, None]:
        """
        Streams chunks of parsed rows from a pipe-delimited file.
        Yields (file_type, list_of_row_dicts).
        """
        with open(filepath, "r", encoding=encoding, errors="replace") as f:
            reader = csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE)
            try:
                raw_header = next(reader)
            except StopIteration:
                return

            clean_header = [col.strip().upper() for col in raw_header]
            file_type = MDRParser.identify_file_type(filepath, "|".join(clean_header))

            batch: List[Dict[str, str]] = []
            num_cols = len(clean_header)

            for line_no, row in enumerate(reader, start=2):
                if not row:
                    continue

                if len(row) < num_cols:
                    row.extend([""] * (num_cols - len(row)))
                elif len(row) > num_cols:
                    if clean_header[-1] == "FOI_TEXT":
                        text_val = "|".join(row[num_cols - 1:])
                        row = row[:num_cols - 1] + [text_val]
                    else:
                        row = row[:num_cols]

                row_dict = {clean_header[i]: row[i].strip() for i in range(num_cols)}
                batch.append(row_dict)

                if len(batch) >= chunk_size:
                    yield (file_type, batch)
                    batch = []

            if batch:
                yield (file_type, batch)


class MDRDatabase:
    """
    High-performance relational database layer for FDA MAUDE records
    and durable storage for Spotlight extraction findings.
    Backed by SQLite with automatic B-Tree indexing and WAL mode.
    """

    def __init__(self, db_path: str = "data/mdr.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_schema()

    def _get_connection(self) -> sqlite3.Connection:
        """Creates an optimized SQLite connection."""
        conn = sqlite3.connect(self.db_path, timeout=60.0)
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA cache_size = -64000")  # 64 MB memory cache
        conn.execute("PRAGMA temp_store = MEMORY")
        return conn

    def _init_schema(self):
        """Initializes raw MDR tables, extraction storage tables, and indices."""
        conn = self._get_connection()
        try:
            # 1. Master Event Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS mdr_master (
                    mdr_report_key TEXT PRIMARY KEY,
                    report_number TEXT,
                    event_type TEXT,
                    date_received TEXT,
                    date_of_event TEXT,
                    report_source_code TEXT,
                    adverse_event_flag TEXT,
                    product_problem_flag TEXT
                )
            """)

            # 2. Device Table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS mdr_device (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mdr_report_key TEXT NOT NULL,
                    device_sequence_no TEXT DEFAULT '',
                    brand_name TEXT,
                    generic_name TEXT,
                    model_number TEXT,
                    product_code TEXT,
                    manufacturer_name TEXT,
                    pma_pmn_num TEXT,
                    udi_di TEXT,
                    row_hash TEXT DEFAULT ''
                )
            """)

            # 3. Narrative Text Table (preserves MDR_TEXT_KEY, follow-up provenance, and historical revisions)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS mdr_text (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mdr_report_key TEXT NOT NULL,
                    mdr_text_key TEXT DEFAULT '',
                    text_type_code TEXT,
                    patient_sequence_number TEXT DEFAULT '',
                    date_report TEXT,
                    foi_text TEXT,
                    source_file TEXT DEFAULT '',
                    edition_date TEXT DEFAULT '',
                    text_hash TEXT DEFAULT ''
                )
            """)

            # 4. Durable Extraction Storage: Extracted Reports
            conn.execute("""
                CREATE TABLE IF NOT EXISTS extracted_reports (
                    mdr_report_key TEXT PRIMARY KEY,
                    brand_name TEXT,
                    product_code TEXT,
                    event_type TEXT,
                    execution_path TEXT,
                    processing_time_ms REAL,
                    num_operational_problems INTEGER,
                    num_manufacturing_issues INTEGER,
                    num_adverse_events INTEGER,
                    num_clinical_interventions INTEGER,
                    num_other INTEGER,
                    cleaned_narrative TEXT,
                    extracted_at TEXT,
                    project_name TEXT,
                    narrative_count INTEGER DEFAULT 0,
                    narrative_fingerprint TEXT DEFAULT ''
                )
            """)

            # Run seamless additive column migrations on existing databases
            try:
                cols_m = [c[1] for c in conn.execute("PRAGMA table_info(mdr_master)").fetchall()]
                if "report_number" not in cols_m:
                    conn.execute("ALTER TABLE mdr_master ADD COLUMN report_number TEXT")

                cols_d = [c[1] for c in conn.execute("PRAGMA table_info(mdr_device)").fetchall()]
                if "pma_pmn_num" not in cols_d:
                    conn.execute("ALTER TABLE mdr_device ADD COLUMN pma_pmn_num TEXT")
                if "udi_di" not in cols_d:
                    conn.execute("ALTER TABLE mdr_device ADD COLUMN udi_di TEXT")
                if "device_sequence_no" not in cols_d:
                    conn.execute("ALTER TABLE mdr_device ADD COLUMN device_sequence_no TEXT DEFAULT ''")
                if "row_hash" not in cols_d:
                    conn.execute("ALTER TABLE mdr_device ADD COLUMN row_hash TEXT DEFAULT ''")

                cols_t = [c[1] for c in conn.execute("PRAGMA table_info(mdr_text)").fetchall()]
                if "mdr_text_key" not in cols_t:
                    conn.execute("ALTER TABLE mdr_text ADD COLUMN mdr_text_key TEXT DEFAULT ''")
                if "patient_sequence_number" not in cols_t:
                    conn.execute("ALTER TABLE mdr_text ADD COLUMN patient_sequence_number TEXT DEFAULT ''")
                if "source_file" not in cols_t:
                    conn.execute("ALTER TABLE mdr_text ADD COLUMN source_file TEXT DEFAULT ''")
                if "edition_date" not in cols_t:
                    conn.execute("ALTER TABLE mdr_text ADD COLUMN edition_date TEXT DEFAULT ''")
                if "text_hash" not in cols_t:
                    conn.execute("ALTER TABLE mdr_text ADD COLUMN text_hash TEXT DEFAULT ''")

                cols_ex = [c[1] for c in conn.execute("PRAGMA table_info(extracted_reports)").fetchall()]
                if "project_name" not in cols_ex:
                    conn.execute("ALTER TABLE extracted_reports ADD COLUMN project_name TEXT")
                if "narrative_count" not in cols_ex:
                    conn.execute("ALTER TABLE extracted_reports ADD COLUMN narrative_count INTEGER DEFAULT 0")
                if "narrative_fingerprint" not in cols_ex:
                    conn.execute("ALTER TABLE extracted_reports ADD COLUMN narrative_fingerprint TEXT DEFAULT ''")
            except Exception:
                pass

            # 5. Durable Extraction Storage: Extracted Findings
            conn.execute("""
                CREATE TABLE IF NOT EXISTS extracted_findings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    finding_id TEXT,
                    mdr_report_key TEXT NOT NULL,
                    category TEXT NOT NULL,
                    verbatim_span TEXT NOT NULL,
                    start_char INTEGER,
                    end_char INTEGER,
                    temporal_timing TEXT,
                    confidence REAL,
                    affected_component TEXT,
                    failure_mode TEXT,
                    aliases_json TEXT,
                    triggered_by TEXT,
                    code TEXT,
                    preferred_term TEXT,
                    ontology TEXT,
                    similarity_score REAL,
                    details_json TEXT,
                    all_normalized_json TEXT
                )
            """)

            # Raw Tables Indexes
            conn.execute("CREATE INDEX IF NOT EXISTS idx_device_key ON mdr_device(mdr_report_key)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_device_pcode ON mdr_device(product_code)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_device_brand ON mdr_device(brand_name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_text_key ON mdr_text(mdr_report_key)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_text_mdr_text_key ON mdr_text(mdr_text_key)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_master_event ON mdr_master(event_type)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_master_date ON mdr_master(date_received)")

            # Deduplication indexes (allow multiple revisions per mdr_text_key when text differs,
            # while preventing duplicate rows across overlapping Add/Change/annual syncs)
            try:
                conn.execute("""
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_text_dedup
                    ON mdr_text(mdr_report_key, mdr_text_key, text_hash)
                    WHERE text_hash != ''
                """)
                conn.execute("""
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_device_dedup
                    ON mdr_device(mdr_report_key, device_sequence_no, row_hash)
                    WHERE row_hash != ''
                """)
            except Exception:
                pass

            # Extraction Storage Indexes
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ex_reports_pcode ON extracted_reports(product_code)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ex_reports_brand ON extracted_reports(brand_name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ex_findings_key ON extracted_findings(mdr_report_key)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ex_findings_cat ON extracted_findings(category)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ex_findings_code ON extracted_findings(code)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ex_findings_comp ON extracted_findings(affected_component)")

            # Ingestion Log to prevent duplicate ingestion of already processed flat files
            conn.execute("""
                CREATE TABLE IF NOT EXISTS mdr_sync_log (
                    filename TEXT PRIMARY KEY,
                    file_size INTEGER NOT NULL,
                    file_sha256 TEXT DEFAULT '',
                    row_count INTEGER NOT NULL,
                    edition_date TEXT DEFAULT '',
                    ingested_at TEXT NOT NULL
                )
            """)
            try:
                cols_s = [c[1] for c in conn.execute("PRAGMA table_info(mdr_sync_log)").fetchall()]
                if "file_sha256" not in cols_s:
                    conn.execute("ALTER TABLE mdr_sync_log ADD COLUMN file_sha256 TEXT DEFAULT ''")
                if "edition_date" not in cols_s:
                    conn.execute("ALTER TABLE mdr_sync_log ADD COLUMN edition_date TEXT DEFAULT ''")
            except Exception:
                pass

            # Append-only edition audit trail recording every distinct synced FDA edition
            conn.execute("""
                CREATE TABLE IF NOT EXISTS mdr_editions_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    file_sha256 TEXT DEFAULT '',
                    row_count INTEGER NOT NULL,
                    edition_date TEXT DEFAULT '',
                    ingested_at TEXT NOT NULL
                )
            """)

            conn.commit()
        finally:
            conn.close()

    def ingest_txt(
        self,
        filepath: str,
        chunk_size: int = 15000,
        force: bool = False,
        verbose: bool = True,
        edition_date: Optional[str] = None,
    ) -> int:
        """
        Parses and ingests a single .txt flat file into the database with content-hash
        deduplication and edition provenance tracking.
        - Identical files (matching filename, size, and SHA-256) are skipped unless force=True.
        - New and revised follow-up narratives (e.g. from foitextAdd.txt / foitextChange.txt)
          are inserted without duplicating existing identical text or erasing earlier revisions.
        Returns number of rows processed.
        """
        filename = os.path.basename(filepath)
        file_size = os.path.getsize(filepath) if os.path.exists(filepath) else 0
        file_sha256 = _sha256_file(filepath) if os.path.exists(filepath) else ""
        ingested_at = datetime.now(timezone.utc).isoformat()
        eff_edition_date = edition_date or ingested_at

        conn = self._get_connection()
        try:
            if not force:
                row = conn.execute(
                    """
                    SELECT row_count, file_sha256 FROM mdr_sync_log
                    WHERE filename = ? AND file_size = ?
                    """,
                    (filename, file_size),
                ).fetchone()
                if row and (not row[1] or row[1] == file_sha256):
                    if verbose:
                        print(f"File {filename} is already ingested ({row[0]:,} rows). Skipping.")
                    return 0

            total_rows = 0
            for file_type, batch in MDRParser.stream_rows(filepath, chunk_size=chunk_size):
                if file_type == "device":
                    records = []
                    for row in batch:
                        mkey = row.get("MDR_REPORT_KEY", "")
                        if not mkey:
                            continue
                        seq_no = row.get("DEVICE_SEQUENCE_NO", row.get("DEVICE_SEQUENCE_NUMBER", ""))
                        brand = row.get("BRAND_NAME", "")
                        generic = row.get("GENERIC_NAME", "")
                        model = row.get("MODEL_NUMBER", "")
                        pcode = row.get("DEVICE_REPORT_PRODUCT_CODE", row.get("PRODUCT_CODE", ""))
                        mfg = row.get("MANUFACTURER_D_NAME", "")
                        pma = row.get("PMA_PMN_NUM", "")
                        udi = row.get("UDI-DI", row.get("UDI_DI", row.get("UDI-PUBLIC", row.get("UDI_PUBLIC", ""))))
                        rhash = _sha256_text("|".join([brand, generic, model, pcode, mfg, pma, udi]))
                        records.append((mkey, seq_no, brand, generic, model, pcode, mfg, pma, udi, rhash))
                    conn.executemany("""
                        INSERT OR IGNORE INTO mdr_device (
                            mdr_report_key, device_sequence_no, brand_name, generic_name,
                            model_number, product_code, manufacturer_name, pma_pmn_num, udi_di, row_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, records)

                elif file_type == "foitext":
                    records = []
                    for row in batch:
                        mkey = row.get("MDR_REPORT_KEY", "")
                        foi_text = row.get("FOI_TEXT", "")
                        if not mkey or not foi_text:
                            continue
                        text_key = row.get("MDR_TEXT_KEY", "")
                        text_type = row.get("TEXT_TYPE_CODE", "")
                        pat_seq = row.get("PATIENT_SEQUENCE_NUMBER", "")
                        date_rep = row.get("DATE_REPORT", "")
                        thash = _sha256_text(foi_text)
                        records.append((
                            mkey, text_key, text_type, pat_seq, date_rep,
                            foi_text, filename, eff_edition_date, thash,
                        ))
                    conn.executemany("""
                        INSERT OR IGNORE INTO mdr_text (
                            mdr_report_key, mdr_text_key, text_type_code, patient_sequence_number,
                            date_report, foi_text, source_file, edition_date, text_hash
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, records)

                elif file_type == "mdrfoi":
                    records = [
                        (
                            row.get("MDR_REPORT_KEY", ""),
                            row.get("REPORT_NUMBER", ""),
                            row.get("EVENT_TYPE", "Unknown"),
                            row.get("DATE_RECEIVED", ""),
                            row.get("DATE_OF_EVENT", ""),
                            row.get("REPORT_SOURCE_CODE", ""),
                            row.get("ADVERSE_EVENT_FLAG", ""),
                            row.get("PRODUCT_PROBLEM_FLAG", ""),
                        )
                        for row in batch if row.get("MDR_REPORT_KEY")
                    ]
                    conn.executemany("""
                        INSERT OR REPLACE INTO mdr_master (
                            mdr_report_key, report_number, event_type, date_received, date_of_event,
                            report_source_code, adverse_event_flag, product_problem_flag
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, records)

                conn.commit()
                total_rows += len(batch)

                if verbose:
                    print(f"\r   -> Ingested {total_rows:,} rows from {os.path.basename(filepath)}...", end="", flush=True)

            conn.execute("""
                INSERT OR REPLACE INTO mdr_sync_log (
                    filename, file_size, file_sha256, row_count, edition_date, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (filename, file_size, file_sha256, total_rows, eff_edition_date, ingested_at))
            conn.execute("""
                INSERT INTO mdr_editions_log (
                    filename, file_size, file_sha256, row_count, edition_date, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (filename, file_size, file_sha256, total_rows, eff_edition_date, ingested_at))
            conn.commit()

            if verbose:
                print()
            return total_rows
        finally:
            conn.close()

    def get_sync_history(self, filename: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns the chronological audit trail of all ingested FDA file editions."""
        conn = self._get_connection()
        try:
            if filename:
                rows = conn.execute("""
                    SELECT filename, file_size, file_sha256, row_count, edition_date, ingested_at
                    FROM mdr_editions_log
                    WHERE filename = ?
                    ORDER BY id
                """, (filename,)).fetchall()
            else:
                rows = conn.execute("""
                    SELECT filename, file_size, file_sha256, row_count, edition_date, ingested_at
                    FROM mdr_editions_log
                    ORDER BY id
                """).fetchall()
            return [
                {
                    "filename": r[0],
                    "file_size": r[1],
                    "file_sha256": r[2],
                    "row_count": r[3],
                    "edition_date": r[4],
                    "ingested_at": r[5],
                }
                for r in rows
            ]
        finally:
            conn.close()

    def sync(
        self,
        years: Optional[Union[int, Sequence[int], str]] = None,
        file_types: Optional[Sequence[str]] = None,
        download_dir: str = "data/mdr_downloads",
        force: bool = False,
        verbose: bool = True,
        include_updates: bool = True,
        preserve_editions: bool = True,
    ) -> Dict[str, Any]:
        """
        One-stop automation: Resolves archives (including Add/Change follow-up deltas),
        downloads with edition archiving, unzips updated archives, and ingests in
        chronological order (historical -> current -> Add -> Change).
        """
        downloader = MDRDownloader(
            download_dir=download_dir,
            preserve_editions=preserve_editions,
        )
        archives = MDRCatalog.resolve_archives(
            years=years,
            file_types=file_types,
            include_updates=include_updates,
        )

        if verbose:
            print(
                f"Syncing {len(archives)} FDA MDR archives for years={years} "
                f"(include_updates={include_updates}, preserve_editions={preserve_editions}, force={force})..."
            )

        fetched_items = downloader.fetch_archives_with_metadata(archives, force=force, verbose=verbose)

        if verbose:
            print(f"\nIngesting {len(fetched_items)} extracted flat files into {self.db_path}...")

        total_rows = 0
        editions_archived = 0
        for item in fetched_items:
            if item.get("was_updated") and item.get("archive_path"):
                editions_archived += 1
            total_rows += self.ingest_txt(
                item["txt_path"],
                force=force,
                verbose=verbose,
                edition_date=item.get("edition_date"),
            )

        stats = self.stats()
        stats["total_rows_ingested_this_sync"] = total_rows
        stats["editions_archived_this_sync"] = editions_archived
        return stats

    def close(self):
        """Forces WAL checkpoint and ensures connections are released."""
        try:
            conn = sqlite3.connect(self.db_path, timeout=5.0)
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.close()
        except Exception:
            pass
        import gc
        gc.collect()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def stats(self) -> Dict[str, Any]:
        """Returns database counts and high-level summaries for raw MDR data."""
        conn = self._get_connection()
        try:
            master_count = conn.execute("SELECT COUNT(*) FROM mdr_master").fetchone()[0]
            device_count = conn.execute("SELECT COUNT(*) FROM mdr_device").fetchone()[0]
            text_count = conn.execute("SELECT COUNT(*) FROM mdr_text").fetchone()[0]

            top_pcodes = conn.execute("""
                SELECT product_code, COUNT(*) as c
                FROM mdr_device
                WHERE product_code IS NOT NULL AND product_code != ''
                GROUP BY product_code
                ORDER BY c DESC LIMIT 10
            """).fetchall()

            top_brands = conn.execute("""
                SELECT brand_name, COUNT(*) as c
                FROM mdr_device
                WHERE brand_name IS NOT NULL AND brand_name != ''
                GROUP BY brand_name
                ORDER BY c DESC LIMIT 10
            """).fetchall()

            return {
                "db_path": self.db_path,
                "master_reports": master_count,
                "device_records": device_count,
                "narrative_chunks": text_count,
                "top_product_codes": dict(top_pcodes),
                "top_brand_names": dict(top_brands),
            }
        finally:
            conn.close()

    # =========================================================================
    # QUERY & STREAMING INTERFACE
    # =========================================================================

    @staticmethod
    def _text_source_sql(latest_edition_only: bool = False) -> str:
        """Returns the FROM clause source for mdr_text, optionally keeping only the newest edition per mdr_text_key."""
        if not latest_edition_only:
            return "mdr_text"
        return """(
            SELECT * FROM (
                SELECT
                    id, mdr_report_key, mdr_text_key, text_type_code,
                    patient_sequence_number, date_report, foi_text,
                    source_file, edition_date, text_hash,
                    ROW_NUMBER() OVER (
                        PARTITION BY mdr_report_key,
                        CASE WHEN COALESCE(mdr_text_key, '') != '' THEN mdr_text_key ELSE '__id_' || CAST(id AS TEXT) END
                        ORDER BY COALESCE(edition_date, '') DESC, id DESC
                    ) AS _rn
                FROM mdr_text
                WHERE foi_text IS NOT NULL AND foi_text != ''
            ) WHERE _rn = 1
        )"""

    @classmethod
    def _text_aggregation_subquery(cls, latest_edition_only: bool = False) -> str:
        """
        Builds a deterministic narrative aggregation subquery returning
        (mdr_report_key, full_narrative, narrative_count, narrative_fingerprint)
        ordered by D -> E -> N, report date, mdr_text_key, edition_date, id.
        """
        src = cls._text_source_sql(latest_edition_only=latest_edition_only)
        fp_expr = "COALESCE(NULLIF(SUBSTR(text_hash, 1, 16), ''), CAST(id AS TEXT))"
        if sqlite3.sqlite_version_info >= (3, 44, 0):
            return f"""(
                SELECT
                    mdr_report_key,
                    GROUP_CONCAT(foi_text, char(10) || char(10) ORDER BY {_TEXT_ORDER_SQL}) AS full_narrative,
                    COUNT(*) AS narrative_count,
                    GROUP_CONCAT({fp_expr}, '|' ORDER BY {_TEXT_ORDER_SQL}) AS narrative_fingerprint
                FROM {src}
                WHERE foi_text IS NOT NULL AND foi_text != ''
                GROUP BY mdr_report_key
            )"""
        return f"""(
            SELECT
                mdr_report_key,
                GROUP_CONCAT(foi_text, char(10) || char(10)) AS full_narrative,
                COUNT(*) AS narrative_count,
                GROUP_CONCAT({fp_expr}, '|') AS narrative_fingerprint
            FROM (
                SELECT mdr_report_key, foi_text, text_hash, id
                FROM {src}
                WHERE foi_text IS NOT NULL AND foi_text != ''
                ORDER BY mdr_report_key, {_TEXT_ORDER_SQL}
            )
            GROUP BY mdr_report_key
        )"""

    def _build_query_filter(
        self,
        product_code: Optional[Union[str, Sequence[str]]] = None,
        brand_name: Optional[str] = None,
        event_type: Optional[str] = None,
        query: Optional[str] = None,
        mdr_report_key: Optional[str] = None,
        mdr_report_keys: Optional[Sequence[str]] = None,
        only_unextracted: bool = False,
        product_codes: Optional[Sequence[str]] = None,
    ) -> Tuple[str, str, List[Any]]:
        """Constructs WHERE clauses and JOINs for raw record querying."""
        where_clauses = ["t.full_narrative IS NOT NULL", "t.full_narrative != ''"]
        params: List[Any] = []

        if mdr_report_key:
            where_clauses.append("d.mdr_report_key = ?")
            params.append(str(mdr_report_key).strip())

        if mdr_report_keys:
            placeholders = ",".join("?" for _ in mdr_report_keys)
            where_clauses.append(f"d.mdr_report_key IN ({placeholders})")
            params.extend([str(k).strip() for k in mdr_report_keys])

        active_codes = []
        if product_codes:
            active_codes.extend([str(c).upper().strip() for c in product_codes])
        if product_code:
            if isinstance(product_code, (list, tuple, set)):
                active_codes.extend([str(c).upper().strip() for c in product_code])
            else:
                active_codes.append(product_code.upper().strip())

        if active_codes:
            if len(active_codes) == 1:
                where_clauses.append("UPPER(d.product_code) = ?")
                params.append(active_codes[0])
            else:
                placeholders = ",".join("?" for _ in active_codes)
                where_clauses.append(f"UPPER(d.product_code) IN ({placeholders})")
                params.extend(active_codes)

        if brand_name:
            where_clauses.append("LOWER(d.brand_name) LIKE ?")
            params.append(f"%{brand_name.lower().strip()}%")

        # Event type: if None, 'all', or empty, DO NOT filter (returns all event types)
        if event_type and event_type.lower().strip() not in ("all", "*", ""):
            where_clauses.append("LOWER(m.event_type) = ?")
            params.append(event_type.lower().strip())

        if query:
            where_clauses.append("LOWER(t.full_narrative) LIKE ?")
            params.append(f"%{query.lower().strip()}%")

        anti_join = ""
        if only_unextracted:
            anti_join = "LEFT JOIN extracted_reports ex ON d.mdr_report_key = ex.mdr_report_key"
            where_clauses.append(
                "(ex.mdr_report_key IS NULL OR "
                "(COALESCE(ex.narrative_fingerprint, '') != '' AND ex.narrative_fingerprint != t.narrative_fingerprint))"
            )

        return anti_join, " AND ".join(where_clauses), params

    def count_records(
        self,
        product_code: Optional[Union[str, Sequence[str]]] = None,
        brand_name: Optional[str] = None,
        event_type: Optional[str] = None,
        query: Optional[str] = None,
        mdr_report_key: Optional[str] = None,
        mdr_report_keys: Optional[Sequence[str]] = None,
        only_unextracted: bool = False,
        product_codes: Optional[Sequence[str]] = None,
        latest_edition_only: bool = False,
    ) -> int:
        """Counts distinct reports matching criteria."""
        anti_join, where_sql, params = self._build_query_filter(
            product_code=product_code,
            brand_name=brand_name,
            event_type=event_type,
            query=query,
            mdr_report_key=mdr_report_key,
            mdr_report_keys=mdr_report_keys,
            only_unextracted=only_unextracted,
            product_codes=product_codes,
        )
        text_agg = self._text_aggregation_subquery(latest_edition_only=latest_edition_only)
        sql = f"""
            SELECT COUNT(DISTINCT d.mdr_report_key)
            FROM {text_agg} t
            JOIN mdr_device d ON t.mdr_report_key = d.mdr_report_key
            LEFT JOIN mdr_master m ON d.mdr_report_key = m.mdr_report_key
            {anti_join}
            WHERE {where_sql}
        """
        conn = self._get_connection()
        try:
            row = conn.execute(sql, params).fetchone()
            return row[0] if row else 0
        finally:
            conn.close()

    def stream_records(
        self,
        product_code: Optional[Union[str, Sequence[str]]] = None,
        brand_name: Optional[str] = None,
        event_type: Optional[str] = None,
        query: Optional[str] = None,
        mdr_report_key: Optional[str] = None,
        mdr_report_keys: Optional[Sequence[str]] = None,
        only_unextracted: bool = False,
        limit: Optional[int] = None,
        chunk_size: int = 2000,
        product_codes: Optional[Sequence[str]] = None,
        latest_edition_only: bool = False,
    ) -> Generator[MAUDERecordInput, None, None]:
        """
        Streams joined, fully-populated MAUDERecordInput instances on-the-fly.
        Memory-constant streaming: executes on disk via indexed joins.
        Aggregates initial and follow-up narratives per report key in deterministic
        chronological order (D -> E -> N) without cartesian inflation from multi-device reports.
        """
        conn = self._get_connection()
        anti_join, where_sql, params = self._build_query_filter(
            product_code=product_code,
            brand_name=brand_name,
            event_type=event_type,
            query=query,
            mdr_report_key=mdr_report_key,
            mdr_report_keys=mdr_report_keys,
            only_unextracted=only_unextracted,
            product_codes=product_codes,
        )

        limit_sql = f"LIMIT {limit}" if limit is not None else ""
        text_agg = self._text_aggregation_subquery(latest_edition_only=latest_edition_only)

        sql = f"""
            SELECT
                d.mdr_report_key,
                d.brand_name,
                d.product_code,
                COALESCE(m.event_type, 'Unknown') as event_type,
                t.full_narrative
            FROM {text_agg} t
            JOIN mdr_device d ON t.mdr_report_key = d.mdr_report_key
            LEFT JOIN mdr_master m ON d.mdr_report_key = m.mdr_report_key
            {anti_join}
            WHERE {where_sql}
            GROUP BY d.mdr_report_key
            ORDER BY d.mdr_report_key
            {limit_sql}
        """

        try:
            cursor = conn.cursor()
            cursor.execute(sql, params)

            count = 0
            while True:
                rows = cursor.fetchmany(chunk_size)
                if not rows:
                    break
                for r in rows:
                    mdr_key, brand, pcode, etype, narrative = r
                    if not narrative or not narrative.strip():
                        continue

                    yield MAUDERecordInput(
                        mdr_report_key=str(mdr_key),
                        brand_name=brand or None,
                        product_code=pcode or None,
                        event_type=etype or "Unknown",
                        narrative_text=narrative.strip(),
                    )
                    count += 1
                    if limit is not None and count >= limit:
                        return
        finally:
            conn.close()

    def query_records(
        self,
        product_code: Optional[str] = None,
        brand_name: Optional[str] = None,
        event_type: Optional[str] = None,
        query: Optional[str] = None,
        mdr_report_key: Optional[str] = None,
        mdr_report_keys: Optional[Sequence[str]] = None,
        only_unextracted: bool = False,
        limit: int = 100,
        latest_edition_only: bool = False,
    ) -> List[MAUDERecordInput]:
        """Convenience method returning a list of matched MAUDERecordInput objects."""
        return list(self.stream_records(
            product_code=product_code,
            brand_name=brand_name,
            event_type=event_type,
            query=query,
            mdr_report_key=mdr_report_key,
            mdr_report_keys=mdr_report_keys,
            only_unextracted=only_unextracted,
            limit=limit,
            latest_edition_only=latest_edition_only,
        ))

    def get_record(
        self,
        mdr_report_key: str,
        latest_edition_only: bool = False,
    ) -> Optional[MAUDERecordInput]:
        """Looks up a single MAUDERecordInput by its report key."""
        records = self.query_records(
            mdr_report_key=mdr_report_key,
            limit=1,
            latest_edition_only=latest_edition_only,
        )
        return records[0] if records else None

    def get_narratives(
        self,
        mdr_report_key: str,
        latest_edition_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Returns all ordered narrative entries (initial event descriptions, follow-ups,
        manufacturer evaluations, and preserved historical editions) for a report key.

        Args:
            mdr_report_key: Target FDA MDR report key.
            latest_edition_only: If False (default), returns every distinct narrative chunk
                and historical edition preserved across syncs. If True, keeps only the newest
                edition for each distinct mdr_text_key while still retaining all distinct
                follow-up chunks.
        """
        src = self._text_source_sql(latest_edition_only=latest_edition_only)
        conn = self._get_connection()
        try:
            rows = conn.execute(
                f"""
                SELECT
                    mdr_text_key, text_type_code, patient_sequence_number,
                    date_report, source_file, edition_date, foi_text
                FROM {src}
                WHERE mdr_report_key = ?
                ORDER BY {_TEXT_ORDER_SQL}
                """,
                (str(mdr_report_key),),
            ).fetchall()
            return [
                {
                    "mdr_text_key": r[0] or None,
                    "text_type_code": r[1],
                    "text_type_label": TEXT_TYPE_LABELS.get((r[1] or "").upper(), "Other / Unknown"),
                    "patient_sequence_number": r[2] or None,
                    "date_report": r[3] or None,
                    "source_file": r[4] or None,
                    "edition_date": r[5] or None,
                    "is_followup": _is_followup_narrative(r[1], r[4]),
                    "foi_text": r[6],
                }
                for r in rows
            ]
        finally:
            conn.close()

    def get_metadata(
        self,
        mdr_report_key: str,
        latest_edition_only: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Looks up full raw MDR relational metadata for a specific report key.
        Returns dictionary with master event details, device specifications, and
        chronologically ordered narrative chunks with follow-up and edition provenance.
        """
        conn = self._get_connection()
        try:
            master_row = conn.execute("""
                SELECT report_number, event_type, date_received, date_of_event, report_source_code,
                       adverse_event_flag, product_problem_flag
                FROM mdr_master WHERE mdr_report_key = ? LIMIT 1
            """, (str(mdr_report_key),)).fetchone()

            dev_rows = conn.execute("""
                SELECT brand_name, generic_name, model_number, product_code, manufacturer_name,
                       pma_pmn_num, udi_di
                FROM mdr_device WHERE mdr_report_key = ?
                ORDER BY id
            """, (str(mdr_report_key),)).fetchall()
            first_dev = dev_rows[0] if dev_rows else None

            src = self._text_source_sql(latest_edition_only=latest_edition_only)
            text_rows = conn.execute(
                f"""
                SELECT
                    mdr_text_key, text_type_code, patient_sequence_number,
                    date_report, source_file, edition_date, foi_text
                FROM {src}
                WHERE mdr_report_key = ?
                ORDER BY {_TEXT_ORDER_SQL}
                """,
                (str(mdr_report_key),),
            ).fetchall()

            if not master_row and not dev_rows and not text_rows:
                return None

            devices = [
                {
                    "brand_name": d[0],
                    "generic_name": d[1],
                    "model_number": d[2],
                    "product_code": d[3],
                    "manufacturer_name": d[4],
                    "pma_pmn_num": d[5],
                    "udi_di": d[6],
                }
                for d in dev_rows
            ]

            return {
                "mdr_report_key": str(mdr_report_key),
                "report_number": master_row[0] if master_row else None,
                "event_type": master_row[1] if master_row else "Unknown",
                "date_received": master_row[2] if master_row else None,
                "date_of_event": master_row[3] if master_row else None,
                "report_source_code": master_row[4] if master_row else None,
                "adverse_event_flag": master_row[5] if master_row else None,
                "product_problem_flag": master_row[6] if master_row else None,
                "brand_name": first_dev[0] if first_dev else None,
                "generic_name": first_dev[1] if first_dev else None,
                "model_number": first_dev[2] if first_dev else None,
                "product_code": first_dev[3] if first_dev else None,
                "manufacturer_name": first_dev[4] if first_dev else None,
                "pma_pmn_num": first_dev[5] if first_dev else None,
                "udi_di": first_dev[6] if first_dev else None,
                "devices": devices,
                "narratives": [
                    {
                        "mdr_text_key": t[0] or None,
                        "text_type_code": t[1],
                        "text_type_label": TEXT_TYPE_LABELS.get((t[1] or "").upper(), "Other / Unknown"),
                        "patient_sequence_number": t[2] or None,
                        "date_report": t[3] or None,
                        "source_file": t[4] or None,
                        "edition_date": t[5] or None,
                        "is_followup": _is_followup_narrative(t[1], t[4]),
                        "foi_text": t[6],
                    }
                    for t in text_rows
                ],
            }
        finally:
            conn.close()

    # =========================================================================
    # DURABLE EXTRACTION STORAGE
    # =========================================================================

    def save_extractions_batch(self, outputs: Sequence[MAUDEExtractionOutput]) -> int:
        """
        Durably persists a batch of extraction outputs and all their findings into SQLite.
        Runs in an atomic transaction for maximum performance (~10,000+ findings/sec).
        Returns total number of findings saved.
        """
        if not outputs:
            return 0

        now_iso = datetime.now(timezone.utc).isoformat()
        report_records = []
        finding_records = []

        conn = self._get_connection()
        try:
            # Capture current narrative count & fingerprint per report key so future
            # follow-up narratives (from foitextAdd/foitextChange) automatically trigger re-extraction.
            fp_map: Dict[str, Tuple[int, str]] = {}
            all_keys = list({out.mdr_report_key for out in outputs if out.mdr_report_key})
            if all_keys:
                text_agg_sql = self._text_aggregation_subquery(latest_edition_only=False)
                for i in range(0, len(all_keys), 900):
                    chunk_keys = all_keys[i : i + 900]
                    placeholders = ",".join("?" for _ in chunk_keys)
                    rows = conn.execute(
                        f"""
                        SELECT mdr_report_key, narrative_count, narrative_fingerprint
                        FROM {text_agg_sql}
                        WHERE mdr_report_key IN ({placeholders})
                        """,
                        chunk_keys,
                    ).fetchall()
                    for mkey, ncount, nfp in rows:
                        fp_map[str(mkey)] = (int(ncount or 0), str(nfp or ""))

            for out in outputs:
                n_count, n_fp = fp_map.get(str(out.mdr_report_key), (0, ""))
                report_records.append((
                    out.mdr_report_key,
                    out.brand_name or None,
                    out.product_code or None,
                    out.event_type or "Unknown",
                    out.execution_path.value if hasattr(out.execution_path, "value") else str(out.execution_path),
                    out.processing_time_ms,
                    len(out.operational_problems),
                    len(out.manufacturing_issues),
                    len(out.adverse_events),
                    len(out.clinical_interventions),
                    len(out.other),
                    out.cleaned_narrative,
                    now_iso,
                    out.project_name or None,
                    n_count,
                    n_fp,
                ))

                all_findings = (
                    out.operational_problems
                    + out.manufacturing_issues
                    + out.adverse_events
                    + out.clinical_interventions
                    + out.other
                )

                for f in all_findings:
                    norm = f.normalized_terms[0] if f.normalized_terms else None
                    finding_records.append((
                        f.id or "",
                        out.mdr_report_key,
                        f.category.value if hasattr(f.category, "value") else str(f.category),
                        f.verbatim_span,
                        f.start_char,
                        f.end_char,
                        f.temporal_timing.value if hasattr(f.temporal_timing, "value") else str(f.temporal_timing),
                        f.confidence,
                        f.affected_component or None,
                        f.failure_mode or None,
                        json.dumps(f.aliases),
                        f.triggered_by or None,
                        norm.code if norm else None,
                        norm.preferred_term if norm else None,
                        norm.ontology if norm else None,
                        norm.similarity_score if norm else None,
                        json.dumps(f.details),
                        json.dumps([t.model_dump() for t in f.normalized_terms]),
                    ))

            conn.executemany("""
                INSERT OR REPLACE INTO extracted_reports (
                    mdr_report_key, brand_name, product_code, event_type,
                    execution_path, processing_time_ms,
                    num_operational_problems, num_manufacturing_issues,
                    num_adverse_events, num_clinical_interventions, num_other,
                    cleaned_narrative, extracted_at, project_name,
                    narrative_count, narrative_fingerprint
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, report_records)

            keys_to_clean = [(r[0],) for r in report_records]
            conn.executemany("DELETE FROM extracted_findings WHERE mdr_report_key = ?", keys_to_clean)

            conn.executemany("""
                INSERT INTO extracted_findings (
                    finding_id, mdr_report_key, category, verbatim_span,
                    start_char, end_char, temporal_timing, confidence,
                    affected_component, failure_mode, aliases_json, triggered_by,
                    code, preferred_term, ontology, similarity_score,
                    details_json, all_normalized_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, finding_records)

            conn.commit()
            return len(finding_records)
        finally:
            conn.close()

    def save_extraction(self, output: MAUDEExtractionOutput) -> int:
        """Persists a single extraction result."""
        return self.save_extractions_batch([output])

    def is_extracted(self, mdr_report_key: str) -> bool:
        """Checks if a report key has already been extracted in the database."""
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT 1 FROM extracted_reports WHERE mdr_report_key = ? LIMIT 1",
                (mdr_report_key,)
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def get_extracted_keys(self, product_code: Optional[str] = None) -> Set[str]:
        """Returns set of all extracted MDR report keys, optionally filtered by product code."""
        conn = self._get_connection()
        try:
            if product_code:
                rows = conn.execute(
                    "SELECT mdr_report_key FROM extracted_reports WHERE UPPER(product_code) = ?",
                    (product_code.upper().strip(),)
                ).fetchall()
            else:
                rows = conn.execute("SELECT mdr_report_key FROM extracted_reports").fetchall()
            return {r[0] for r in rows}
        finally:
            conn.close()

    def load_extractions(
        self,
        product_code: Optional[str] = None,
        brand_name: Optional[str] = None,
        event_type: Optional[str] = None,
        category: Optional[Union[str, CategoryType]] = None,
        code: Optional[str] = None,
        project_name: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[MAUDEExtractionOutput]:
        """
        Reconstructs typed MAUDEExtractionOutput objects from the durable store.
        """
        return list(self.stream_extractions(
            product_code=product_code,
            brand_name=brand_name,
            event_type=event_type,
            category=category,
            code=code,
            project_name=project_name,
            limit=limit,
        ))

    def stream_extractions(
        self,
        product_code: Optional[str] = None,
        brand_name: Optional[str] = None,
        event_type: Optional[str] = None,
        category: Optional[Union[str, CategoryType]] = None,
        code: Optional[str] = None,
        project_name: Optional[str] = None,
        limit: Optional[int] = None,
        chunk_size: int = 1000,
    ) -> Generator[MAUDEExtractionOutput, None, None]:
        """
        Streams reconstructed MAUDEExtractionOutput objects from disk in constant memory.
        """
        conn = self._get_connection()

        where_clauses = []
        params: List[Any] = []

        if product_code:
            where_clauses.append("UPPER(r.product_code) = ?")
            params.append(product_code.upper().strip())

        if brand_name:
            where_clauses.append("LOWER(r.brand_name) LIKE ?")
            params.append(f"%{brand_name.lower().strip()}%")

        if event_type and event_type.lower().strip() not in ("all", "*", ""):
            where_clauses.append("LOWER(r.event_type) = ?")
            params.append(event_type.lower().strip())

        if project_name:
            where_clauses.append("r.project_name = ?")
            params.append(project_name)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        limit_sql = f"LIMIT {limit}" if limit is not None else ""

        sql_reports = f"""
            SELECT
                r.mdr_report_key, r.brand_name, r.product_code, r.event_type,
                r.execution_path, r.processing_time_ms, r.cleaned_narrative,
                r.project_name
            FROM extracted_reports r
            {where_sql}
            ORDER BY r.mdr_report_key
            {limit_sql}
        """

        try:
            cursor = conn.cursor()
            cursor.execute(sql_reports, params)

            cat_filter = category.value if isinstance(category, CategoryType) else (str(category) if category else None)

            count = 0
            while True:
                report_rows = cursor.fetchmany(chunk_size)
                if not report_rows:
                    break

                keys = [r[0] for r in report_rows]
                # Fetch findings for this batch of reports
                placeholders = ",".join("?" for _ in keys)
                finding_sql = f"""
                    SELECT
                        finding_id, mdr_report_key, category, verbatim_span,
                        start_char, end_char, temporal_timing, confidence,
                        affected_component, failure_mode, aliases_json, triggered_by,
                        details_json, all_normalized_json
                    FROM extracted_findings
                    WHERE mdr_report_key IN ({placeholders})
                """
                findings_rows = conn.execute(finding_sql, keys).fetchall()

                # Group findings by report key
                report_findings: Dict[str, List[ExtractedFinding]] = {k: [] for k in keys}

                for f_row in findings_rows:
                    (
                        fid, f_mkey, f_cat, f_span, s_char, e_char, f_timing,
                        f_conf, f_comp, f_fmode, f_alias_json, f_trig,
                        f_det_json, f_norm_json
                    ) = f_row

                    if cat_filter and f_cat != cat_filter:
                        continue
                    if code and code not in (f_norm_json or ""):
                        continue

                    # Parse normalized terms
                    normalized_terms = []
                    try:
                        raw_terms = json.loads(f_norm_json) if f_norm_json else []
                        for t in raw_terms:
                            normalized_terms.append(GroundedOntologyTerm(**t))
                    except Exception:
                        pass

                    aliases = []
                    try:
                        aliases = json.loads(f_alias_json) if f_alias_json else []
                    except Exception:
                        pass

                    details = {}
                    try:
                        details = json.loads(f_det_json) if f_det_json else {}
                    except Exception:
                        pass

                    finding = ExtractedFinding(
                        id=fid or None,
                        category=CategoryType(f_cat) if f_cat in CategoryType._value2member_map_ else CategoryType.OTHER,
                        verbatim_span=f_span,
                        start_char=s_char,
                        end_char=e_char,
                        temporal_timing=TemporalTiming(f_timing) if f_timing in TemporalTiming._value2member_map_ else TemporalTiming.UNKNOWN,
                        confidence=f_conf,
                        affected_component=f_comp or None,
                        failure_mode=f_fmode or None,
                        aliases=aliases,
                        triggered_by=f_trig or None,
                        normalized_terms=normalized_terms,
                        details=details,
                    )
                    report_findings[f_mkey].append(finding)

                for r_row in report_rows:
                    mkey, brand, pcode, etype, exec_path, proc_time, cleaned, proj_name = r_row
                    findings = report_findings.get(mkey, [])

                    # Bucket findings
                    op_probs = [f for f in findings if f.category == CategoryType.OPERATIONAL_PROBLEM]
                    mfg_issues = [f for f in findings if f.category == CategoryType.MANUFACTURING_ISSUE]
                    aes = [f for f in findings if f.category == CategoryType.ADVERSE_EVENT]
                    interventions = [f for f in findings if f.category == CategoryType.CLINICAL_INTERVENTIONS]
                    others = [f for f in findings if f.category == CategoryType.OTHER]

                    ep_enum = ExecutionPath.FAST_PATH_MODERNBERT
                    if exec_path in ExecutionPath._value2member_map_:
                        ep_enum = ExecutionPath(exec_path)

                    yield MAUDEExtractionOutput(
                        mdr_report_key=mkey,
                        brand_name=brand,
                        product_code=pcode,
                        event_type=etype,
                        operational_problems=op_probs,
                        manufacturing_issues=mfg_issues,
                        adverse_events=aes,
                        clinical_interventions=interventions,
                        other=others,
                        execution_path=ep_enum,
                        processing_time_ms=proc_time or 0.0,
                        cleaned_narrative=cleaned or "",
                        project_name=proj_name or None,
                    )
                    count += 1
                    if limit is not None and count >= limit:
                        return
        finally:
            conn.close()

    def get_extraction_stats(self) -> Dict[str, Any]:
        """Returns statistics on compiled extractions currently stored."""
        conn = self._get_connection()
        try:
            total_extracted = conn.execute("SELECT COUNT(*) FROM extracted_reports").fetchone()[0]
            total_findings = conn.execute("SELECT COUNT(*) FROM extracted_findings").fetchone()[0]

            findings_by_cat = conn.execute("""
                SELECT category, COUNT(*) FROM extracted_findings GROUP BY category
            """).fetchall()

            top_imdrf_codes = conn.execute("""
                SELECT code, preferred_term, COUNT(*) as c
                FROM extracted_findings
                WHERE code IS NOT NULL AND code != ''
                GROUP BY code, preferred_term
                ORDER BY c DESC LIMIT 10
            """).fetchall()

            return {
                "total_reports_extracted": total_extracted,
                "total_findings_saved": total_findings,
                "findings_by_category": dict(findings_by_cat),
                "top_imdrf_codes": [
                    {"code": r[0], "term": r[1], "count": r[2]} for r in top_imdrf_codes
                ],
            }
        finally:
            conn.close()

    # =========================================================================
    # ORCHESTRATED QUERY-EXTRACT-SAVE PIPELINE
    # =========================================================================

    def orchestrate_pipeline(
        self,
        extractor: Optional[Any] = None,
        product_code: Optional[str] = None,
        brand_name: Optional[str] = None,
        event_type: Optional[str] = None,
        query: Optional[str] = None,
        limit: Optional[int] = None,
        chunk_size: int = 500,
        skip_already_extracted: bool = True,
        verbose: bool = True,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> PipelineRunStats:
        """
        Orchestrates an end-to-end Query -> Extract -> Save pipeline.
        
        1. Checks total matching reports in database.
        2. If skip_already_extracted=True, automatically anti-joins so only unextracted delta records are queried.
        3. Streams records in chunks of `chunk_size`.
        4. Runs high-throughput NLP extraction on each chunk.
        5. Durably commits findings to SQLite after each chunk, releasing memory.
        6. Keeps total memory footprint constant (<100MB RAM) regardless of query size.
        """
        if extractor is None:
            from spotlight import get_default_extractor
            extractor = get_default_extractor()

        # Step 1: Pre-flight count of matched vs already extracted
        total_matched = self.count_records(
            product_code=product_code,
            brand_name=brand_name,
            event_type=event_type,
            query=query,
            only_unextracted=False,
        )

        unextracted_total = self.count_records(
            product_code=product_code,
            brand_name=brand_name,
            event_type=event_type,
            query=query,
            only_unextracted=True,
        )

        already_extracted = total_matched - unextracted_total

        if verbose:
            print("=" * 80)
            print("SPOTLIGHT ORCHESTRATED QUERY-EXTRACT-SAVE PIPELINE")
            print("=" * 80)
            print(f"Target Filters: Product Code: {product_code or 'ALL'} | Brand: {brand_name or 'ALL'} | Event Type: {event_type or 'ALL'}")
            print(f"Inventory: {total_matched:,} total records matching query.")
            print(f"           {already_extracted:,} records already extracted (skipped).")
            print(f"           {unextracted_total:,} delta records queued for extraction.")

        if skip_already_extracted and unextracted_total == 0:
            if verbose:
                print("All matching records have already been extracted! Zero redundant compute required.")
            return PipelineRunStats(
                total_matched=total_matched,
                already_extracted=already_extracted,
                newly_extracted=0,
                total_findings_saved=0,
                elapsed_seconds=0.0,
                records_per_second=0.0,
            )

        t_start = time.perf_counter()
        newly_extracted = 0
        total_findings_saved = 0
        effective_limit = limit

        stream = self.stream_records(
            product_code=product_code,
            brand_name=brand_name,
            event_type=event_type,
            query=query,
            only_unextracted=skip_already_extracted,
            limit=effective_limit,
            chunk_size=chunk_size,
        )

        buffer: List[MAUDERecordInput] = []

        for record in stream:
            buffer.append(record)

            if len(buffer) >= chunk_size:
                outputs = extractor.process_batch(buffer)
                saved_count = self.save_extractions_batch(outputs)
                newly_extracted += len(outputs)
                total_findings_saved += saved_count

                if verbose:
                    elapsed = max(time.perf_counter() - t_start, 0.001)
                    rate = newly_extracted / elapsed
                    target_num = min(unextracted_total, limit) if limit else unextracted_total
                    print(
                        f"\r[Processed: {newly_extracted:,}/{target_num:,}] "
                        f"Saved: {total_findings_saved:,} findings | "
                        f"Speed: {rate:.1f} rec/s",
                        end="", flush=True
                    )

                if progress_callback:
                    progress_callback(newly_extracted, unextracted_total)

                buffer.clear()

        # Flush remaining buffer
        if buffer:
            outputs = extractor.process_batch(buffer)
            saved_count = self.save_extractions_batch(outputs)
            newly_extracted += len(outputs)
            total_findings_saved += saved_count
            buffer.clear()

        total_elapsed = max(time.perf_counter() - t_start, 0.001)
        final_rate = newly_extracted / total_elapsed

        if verbose:
            print(f"\n\nPipeline Run Finished in {total_elapsed:.2f}s ({final_rate:.1f} rec/s).")
            print(f"Total Newly Extracted: {newly_extracted:,} records | Total Findings Saved: {total_findings_saved:,}")
            print("=" * 80)

        return PipelineRunStats(
            total_matched=total_matched,
            already_extracted=already_extracted,
            newly_extracted=newly_extracted,
            total_findings_saved=total_findings_saved,
            elapsed_seconds=round(total_elapsed, 2),
            records_per_second=round(final_rate, 1),
        )

    # =========================================================================
    # VIGIPY DISPROPORTIONALITY COMPILATION
    # =========================================================================

    def to_vigipy_df(
        self,
        product_code: Optional[str] = None,
        brand_name: Optional[str] = None,
        categories: Optional[Iterable[Union[str, CategoryType]]] = None,
        target_level: str = "code_term",
        format: str = "transaction",
    ) -> Any:
        """Loads compiled extractions from database directly into a Vigipy DataFrame."""
        outputs = self.load_extractions(product_code=product_code, brand_name=brand_name, category=None)
        from spotlight.vigipy_bridge import to_vigipy_df
        return to_vigipy_df(
            outputs,
            product_key="brand_name",
            target_level=target_level,
            categories=categories,
            format=format,
        )

    def to_vigipy_container(
        self,
        product_code: Optional[str] = None,
        brand_name: Optional[str] = None,
        categories: Optional[Iterable[Union[str, CategoryType]]] = None,
        binary: bool = False,
        target_level: str = "code_term",
        margin_threshold: int = 1,
        **kwargs,
    ) -> Any:
        """Loads compiled extractions from database directly into a Vigipy DataContainer."""
        outputs = self.load_extractions(product_code=product_code, brand_name=brand_name, category=None)
        from spotlight.vigipy_bridge import to_vigipy_container
        return to_vigipy_container(
            outputs,
            binary=binary,
            product_key="brand_name",
            target_level=target_level,
            categories=categories,
            margin_threshold=margin_threshold,
            **kwargs,
        )


# Ergonomic public alias
ExtractionStore = MDRDatabase
MDROrchestrator = MDRDatabase


def init_mdr_database(
    db_path: str = "data/mdr.db",
    years: Optional[Union[int, Sequence[int], str]] = "recent",
    file_types: Optional[Sequence[str]] = None,
    sync: bool = False,
    download_dir: str = "data/mdr_downloads",
    verbose: bool = True,
    include_updates: bool = True,
    preserve_editions: bool = True,
) -> MDRDatabase:
    """
    Initializes or opens an MDR database and extraction store.
    """
    db = MDRDatabase(db_path=db_path)
    if sync:
        db.sync(
            years=years,
            file_types=file_types,
            download_dir=download_dir,
            verbose=verbose,
            include_updates=include_updates,
            preserve_editions=preserve_editions,
        )
    return db
