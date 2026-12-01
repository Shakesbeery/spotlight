"""
Unit tests for MDR Database module: Catalog resolution, pipe parsing, relational SQLite ingestion,
and streaming query execution.
"""

import io
import os
import tempfile
import zipfile
from unittest.mock import patch
import pytest
import spotlight
from spotlight.schemas import MAUDERecordInput
from spotlight.mdr_database import (
    MDRCatalog,
    MDRDownloader,
    MDRFileInfo,
    MDRParser,
    MDRDatabase,
    init_mdr_database,
)


def test_mdr_catalog_resolution():
    """Verifies that MDRCatalog resolves canonical FDA URLs across years and file types."""
    # 1. Specific years
    archives_2024 = MDRCatalog.resolve_archives(years=[2024], file_types=["device", "foitext", "mdrfoi"])
    filenames = {a.filename for a in archives_2024}
    assert "device2024.zip" in filenames
    assert "foitext2024.zip" in filenames
    assert any("mdrfoi" in fn for fn in filenames)

    # 2. Recent years
    recent_archives = MDRCatalog.resolve_archives(years="recent")
    assert len(recent_archives) >= 3

    # 3. Canonical URLs format
    for a in archives_2024:
        assert a.url.startswith("https://www.accessdata.fda.gov/MAUDE/ftparea/")
        assert a.url.endswith(".zip")


def test_mdr_parser_and_ingestion():
    """Tests parsing raw pipe-delimited MDR text files and ingesting into SQLite."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_maude.db")
        db = MDRDatabase(db_path=db_path)

        # 1. Create sample device.txt file
        device_txt_path = os.path.join(tmpdir, "device2024.txt")
        with open(device_txt_path, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|DEVICE_EVENT_KEY|IMPLANT_FLAG|DATE_REMOVED_FLAG|DEVICE_SEQUENCE_NO|DATE_RECEIVED|BRAND_NAME|GENERIC_NAME|MANUFACTURER_D_NAME|MANUFACTURER_D_ADDRESS_1|MANUFACTURER_D_ADDRESS_2|MANUFACTURER_D_CITY|MANUFACTURER_D_STATE_CODE|MANUFACTURER_D_ZIP_CODE|MANUFACTURER_D_ZIP_CODE_EXT|MANUFACTURER_D_COUNTRY_CODE|MANUFACTURER_D_POSTAL_CODE|DEVICE_OPERATOR|EXPIRATION_DATE_OF_DEVICE|MODEL_NUMBER|CATALOG_NUMBER|LOT_NUMBER|OTHER_ID_NUMBER|DEVICE_AVAILABILITY|DATE_RETURNED_TO_MANUFACTURER|DEVICE_REPORT_PRODUCT_CODE|DEVICE_AGE_TEXT|DEVICE_EVALUATED_BY_MANUFACTUR\n")
            f.write("10001|1|||1|01/15/2024|Stapler Alpha|Surgical Stapler|MedTech Corp|||||||||||MOD-101||LOT-999||||GAG||\n")
            f.write("10002|2|||1|01/20/2024|Catheter Flow|Balloon Dilatation|Vascular Inc|||||||||||MOD-202||LOT-888||||LIT||\n")
            f.write("10003|3|||1|02/05/2024|Stapler Beta|Surgical Stapler|MedTech Corp|||||||||||MOD-102||LOT-777||||GAG||\n")

        # 2. Create sample foitext.txt file (with multiline text and extra pipes)
        text_txt_path = os.path.join(tmpdir, "foitext2024.txt")
        with open(text_txt_path, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|MDR_TEXT_KEY|TEXT_TYPE_CODE|PATIENT_SEQUENCE_NUMBER|DATE_REPORT|FOI_TEXT\n")
            f.write("10001|T1|D|1|01/15/2024|Intraoperatively, the surgical stapler misfired and had a failure to cut. Acute hemorrhage occurred.\n")
            f.write("10001|T2|E|1|01/16/2024|Evaluation: Visual inspection showed jammed anvil mechanism.\n")
            f.write("10002|T3|D|1|01/20/2024|Balloon burst during inflation causing arterial dissection. Covered stent deployed.\n")
            f.write("10003|T4|D|1|02/05/2024|Stapler jammed during firing. Swapped out device. No injury.\n")

        # 3. Create sample mdrfoi.txt file
        master_txt_path = os.path.join(tmpdir, "mdrfoi.txt")
        with open(master_txt_path, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|EVENT_KEY|REPORT_NUMBER|REPORT_SOURCE_CODE|MANUFACTURER_LINK_FLAG|NUMBER_DEVICES_IN_EVENT|NUMBER_PATIENTS_IN_EVENT|DATE_RECEIVED|ADVERSE_EVENT_FLAG|PRODUCT_PROBLEM_FLAG|DATE_REPORT|DATE_OF_EVENT|REPROCESSED_AND_REUSED_FLAG|REPORTER_OCCUPATION_CODE|HEALTH_PROFESSIONAL|INITIAL_REPORT_TO_FDA|DATE_FACILITY_AWARE|REPORT_DATE|EVENT_TYPE|TYPE_OF_REPORT\n")
            f.write("10001|E1|R1|M|Y|1|1|01/15/2024|Y|Y|||||||||Injury|Initial\n")
            f.write("10002|E2|R2|M|Y|1|1|01/20/2024|Y|N|||||||||Injury|Initial\n")
            f.write("10003|E3|R3|M|Y|1|1|02/05/2024|N|Y|||||||||Malfunction|Initial\n")

        # Ingest all files
        rows_dev = db.ingest_txt(device_txt_path, verbose=False)
        rows_txt = db.ingest_txt(text_txt_path, verbose=False)
        rows_mst = db.ingest_txt(master_txt_path, verbose=False)

        assert rows_dev == 3
        assert rows_txt == 4
        assert rows_mst == 3

        # Test statistics
        stats = db.stats()
        assert stats["device_records"] == 3
        assert stats["narrative_chunks"] == 4
        assert stats["master_reports"] == 3
        assert stats["top_product_codes"]["GAG"] == 2
        assert stats["top_product_codes"]["LIT"] == 1
        db.close()


def test_mdr_database_queries_and_streaming():
    """Verifies relational queries and streaming MAUDERecordInput objects."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_maude.db")
        db = MDRDatabase(db_path=db_path)

        # Setup records
        device_txt = os.path.join(tmpdir, "device.txt")
        with open(device_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|BRAND_NAME|DEVICE_REPORT_PRODUCT_CODE\n")
            f.write("REC-1|Stapler Alpha|GAG\n")
            f.write("REC-2|Catheter Flow|LIT\n")
            f.write("REC-3|Stapler Beta|GAG\n")

        text_txt = os.path.join(tmpdir, "foitext.txt")
        with open(text_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|TEXT_TYPE_CODE|FOI_TEXT\n")
            f.write("REC-1|D|Stapler misfired causing bleeding.\n")
            f.write("REC-1|E|Manufacturer evaluation showed damaged pin.\n")
            f.write("REC-2|D|Catheter balloon ruptured in vivo.\n")
            f.write("REC-3|D|Stapler jammed in jaw.\n")

        master_txt = os.path.join(tmpdir, "mdrfoi.txt")
        with open(master_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|EVENT_TYPE|DATE_RECEIVED\n")
            f.write("REC-1|Injury|2024-01-10\n")
            f.write("REC-2|Injury|2024-01-15\n")
            f.write("REC-3|Malfunction|2024-02-01\n")

        db.ingest_txt(device_txt, verbose=False)
        db.ingest_txt(text_txt, verbose=False)
        db.ingest_txt(master_txt, verbose=False)

        # 1. Query by product code GAG
        gag_records = db.query_records(product_code="GAG")
        assert len(gag_records) == 2
        for r in gag_records:
            assert r.product_code == "GAG"
            assert isinstance(r, MAUDERecordInput)

        # 2. Check multiple narrative chunks are concatenated
        rec_1 = next(r for r in gag_records if r.mdr_report_key == "REC-1")
        assert "Stapler misfired causing bleeding." in rec_1.narrative_text
        assert "Manufacturer evaluation showed damaged pin." in rec_1.narrative_text
        assert rec_1.brand_name == "Stapler Alpha"
        assert rec_1.event_type == "Injury"

        # 3. Query by event type Malfunction
        malfunc_records = db.query_records(event_type="Malfunction")
        assert len(malfunc_records) == 1
        assert malfunc_records[0].mdr_report_key == "REC-3"

        # 4. Stream records with limit
        streamed = list(db.stream_records(limit=2))
        assert len(streamed) == 2

        # 5. Extract findings from streamed records directly with Spotlight!
        extractor = spotlight.get_default_extractor()
        outputs = [extractor.process_record(r) for r in streamed]
        assert len(outputs) == 2
        assert outputs[0].brand_name is not None
        db.close()


def test_init_mdr_database_factory():
    """Verifies factory constructor init_mdr_database."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "factory.db")
        db = init_mdr_database(db_path=db_path, sync=False)
        assert isinstance(db, MDRDatabase)
        assert os.path.exists(db_path)
        stats = db.stats()
        assert stats["master_reports"] == 0
        db.close()


def test_event_type_none_and_all_filtering():
    """Verifies that event_type=None, 'all', or '' queries across all event types."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_events.db")
        db = MDRDatabase(db_path=db_path)

        dev_txt = os.path.join(tmpdir, "dev.txt")
        with open(dev_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|BRAND_NAME|DEVICE_REPORT_PRODUCT_CODE\n1|D1|GAG\n2|D2|GAG\n3|D3|GAG\n")
        txt_txt = os.path.join(tmpdir, "txt.txt")
        with open(txt_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|TEXT_TYPE_CODE|FOI_TEXT\n1|D|Text 1\n2|D|Text 2\n3|D|Text 3\n")
        mst_txt = os.path.join(tmpdir, "mst.txt")
        with open(mst_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|EVENT_TYPE\n1|Injury\n2|Malfunction\n3|Death\n")

        db.ingest_txt(dev_txt, verbose=False)
        db.ingest_txt(txt_txt, verbose=False)
        db.ingest_txt(mst_txt, verbose=False)

        # None -> returns all 3
        assert db.count_records(event_type=None) == 3
        assert len(db.query_records(event_type=None)) == 3

        # "all" -> returns all 3
        assert db.count_records(event_type="all") == 3
        assert len(db.query_records(event_type="all")) == 3

        # "" -> returns all 3
        assert db.count_records(event_type="") == 3

        # Specific event type -> returns 1
        assert db.count_records(event_type="Injury") == 1
        assert db.count_records(event_type="Malfunction") == 1
        assert db.count_records(event_type="Death") == 1
        db.close()


def test_durable_extraction_store_and_roundtrip():
    """Tests saving and loading extractions with full schema preservation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_store.db")
        db = MDRDatabase(db_path=db_path)

        extractor = spotlight.get_default_extractor()
        rec1 = MAUDERecordInput(
            mdr_report_key="R101",
            brand_name="EndoStaple",
            product_code="GAG",
            event_type="Injury",
            narrative_text="Surgical stapler misfired during bowel resection. Acute bleeding observed. Surgeon performed laparotomy.",
        )
        rec2 = MAUDERecordInput(
            mdr_report_key="R102",
            brand_name="AeroBalloon",
            product_code="LIT",
            event_type="Malfunction",
            narrative_text="Catheter balloon burst during inflation. Dark particulate matter discovered in packaging.",
        )

        out1 = extractor.process_record(rec1)
        out2 = extractor.process_record(rec2)

        # Save batch
        saved_findings = db.save_extractions_batch([out1, out2])
        assert saved_findings > 0

        # Check is_extracted
        assert db.is_extracted("R101") is True
        assert db.is_extracted("R102") is True
        assert db.is_extracted("R999") is False

        # Check get_extracted_keys
        keys = db.get_extracted_keys()
        assert keys == {"R101", "R102"}
        keys_gag = db.get_extracted_keys(product_code="GAG")
        assert keys_gag == {"R101"}

        # Load extractions
        loaded = db.load_extractions()
        assert len(loaded) == 2
        r1 = next(r for r in loaded if r.mdr_report_key == "R101")
        assert r1.brand_name == "EndoStaple"
        assert r1.product_code == "GAG"
        assert r1.event_type == "Injury"
        assert len(r1.operational_problems) > 0
        assert len(r1.clinical_interventions) > 0
        # Check normalized term roundtrip
        op = r1.operational_problems[0]
        assert len(op.normalized_terms) > 0
        assert op.normalized_terms[0].code is not None

        # Check stats
        stats = db.get_extraction_stats()
        assert stats["total_reports_extracted"] == 2
        assert stats["total_findings_saved"] == saved_findings
        assert len(stats["top_imdrf_codes"]) > 0

        db.close()


def test_orchestrate_pipeline_delta_deduplication():
    """Verifies that orchestrate_pipeline processes deltas and skips already-extracted reports."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_pipeline.db")
        db = MDRDatabase(db_path=db_path)

        dev_txt = os.path.join(tmpdir, "dev.txt")
        with open(dev_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|BRAND_NAME|DEVICE_REPORT_PRODUCT_CODE\n")
            f.write("P1|Stapler A|GAG\n")
            f.write("P2|Stapler B|GAG\n")
            f.write("P3|Catheter C|LIT\n")

        txt_txt = os.path.join(tmpdir, "txt.txt")
        with open(txt_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|TEXT_TYPE_CODE|FOI_TEXT\n")
            f.write("P1|D|Stapler jammed in tissue.\n")
            f.write("P2|D|Stapler blade broken during cut.\n")
            f.write("P3|D|Balloon ruptured under 5 atm.\n")

        mst_txt = os.path.join(tmpdir, "mst.txt")
        with open(mst_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|EVENT_TYPE\n")
            f.write("P1|Malfunction\n")
            f.write("P2|Injury\n")
            f.write("P3|Malfunction\n")

        db.ingest_txt(dev_txt, verbose=False)
        db.ingest_txt(txt_txt, verbose=False)
        db.ingest_txt(mst_txt, verbose=False)

        extractor = spotlight.get_default_extractor()

        # Step 1: Run pipeline for first 2 records
        stats1 = db.orchestrate_pipeline(extractor=extractor, limit=2, chunk_size=2, verbose=False)
        assert stats1.total_matched == 3
        assert stats1.already_extracted == 0
        assert stats1.newly_extracted == 2
        assert stats1.total_findings_saved > 0

        # Verify only 1 unextracted record remains
        assert db.count_records(only_unextracted=True) == 1
        unextracted = list(db.stream_records(only_unextracted=True))
        assert len(unextracted) == 1
        assert unextracted[0].mdr_report_key == "P3"

        # Step 2: Run pipeline again without limit; it should extract ONLY the delta record P3
        stats2 = db.orchestrate_pipeline(extractor=extractor, verbose=False)
        assert stats2.total_matched == 3
        assert stats2.already_extracted == 2
        assert stats2.newly_extracted == 1

        # Step 3: Run pipeline a third time: all 3 are extracted, 0 delta
        stats3 = db.orchestrate_pipeline(extractor=extractor, verbose=False)
        assert stats3.total_matched == 3
        assert stats3.already_extracted == 3
        assert stats3.newly_extracted == 0
        assert stats3.total_findings_saved == 0

        # Step 4: Vigipy bridges directly from compiled database
        vdf = db.to_vigipy_df()
        assert len(vdf) > 0
        assert "product" in vdf.columns
        assert "finding" in vdf.columns

        container = db.to_vigipy_container()
        assert container is not None

        db.close()


def test_sync_delta_skipping_already_ingested_files():
    """Verifies that ingest_txt and sync skip files already downloaded and ingested."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_sync_skip.db")
        db = MDRDatabase(db_path=db_path)

        dev_txt = os.path.join(tmpdir, "device2024.txt")
        with open(dev_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|BRAND_NAME|DEVICE_REPORT_PRODUCT_CODE\n1|D1|GAG\n")

        # First ingest: ingests 1 row
        rows1 = db.ingest_txt(dev_txt, verbose=False)
        assert rows1 == 1

        # Second ingest with same file: should detect in mdr_sync_log and skip (0 rows)
        rows2 = db.ingest_txt(dev_txt, force=False, verbose=False)
        assert rows2 == 0

        # Ingest with force=True: re-ingests
        rows3 = db.ingest_txt(dev_txt, force=True, verbose=False)
        assert rows3 == 1

        db.close()


def test_get_metadata_and_record_lookup():
    """Verifies looking up raw MDR metadata and records from extraction keys."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_lookup.db")
        db = MDRDatabase(db_path=db_path)

        dev_txt = os.path.join(tmpdir, "dev.txt")
        with open(dev_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|BRAND_NAME|DEVICE_REPORT_PRODUCT_CODE|MODEL_NUMBER\nKEY-77|AcuStaple|GAG|MOD-99\n")
        txt_txt = os.path.join(tmpdir, "txt.txt")
        with open(txt_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|TEXT_TYPE_CODE|DATE_REPORT|FOI_TEXT\nKEY-77|D|2024-03-01|Stapler locked up.\nKEY-77|E|2024-03-15|Lab confirmed anvil crack.\n")
        mst_txt = os.path.join(tmpdir, "mst.txt")
        with open(mst_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|EVENT_TYPE|DATE_RECEIVED|DATE_OF_EVENT|REPORT_SOURCE_CODE\nKEY-77|Injury|2024-03-05|2024-02-28|U\n")

        db.ingest_txt(dev_txt, verbose=False)
        db.ingest_txt(txt_txt, verbose=False)
        db.ingest_txt(mst_txt, verbose=False)

        # 1. get_record
        rec = db.get_record("KEY-77")
        assert rec is not None
        assert rec.mdr_report_key == "KEY-77"
        assert rec.brand_name == "AcuStaple"
        assert rec.event_type == "Injury"
        assert "Stapler locked up." in rec.narrative_text
        assert "Lab confirmed anvil crack." in rec.narrative_text

        # 2. get_metadata
        meta = db.get_metadata("KEY-77")
        assert meta is not None
        assert meta["mdr_report_key"] == "KEY-77"
        assert meta["date_of_event"] == "2024-02-28"
        assert meta["report_source_code"] == "U"
        assert meta["model_number"] == "MOD-99"
        assert len(meta["narratives"]) == 2
        assert meta["narratives"][0]["text_type_code"] == "D"
        assert meta["narratives"][1]["text_type_code"] == "E"

        # 3. non-existent
        assert db.get_record("NON-EXISTENT") is None
        assert db.get_metadata("NON-EXISTENT") is None

        db.close()


def test_multi_device_narrative_deduplication_and_metadata():
    """Verifies that multi-device reports do not cause Cartesian duplication in narrative text,
    and that get_metadata returns all devices in the report."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_multi_dev.db")
        db = MDRDatabase(db_path=db_path)

        # Setup report with 2 devices and 2 narrative chunks
        dev_txt = os.path.join(tmpdir, "dev.txt")
        with open(dev_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|DEVICE_SEQUENCE_NO|BRAND_NAME|DEVICE_REPORT_PRODUCT_CODE|MODEL_NUMBER\n")
            f.write("MULTI-001|1|Device Main|GAG|MOD-A\n")
            f.write("MULTI-001|2|Device Secondary|GAG|MOD-B\n")

        txt_txt = os.path.join(tmpdir, "txt.txt")
        with open(txt_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|MDR_TEXT_KEY|TEXT_TYPE_CODE|FOI_TEXT\n")
            f.write("MULTI-001|T1|D|Chunk one of event narrative.\n")
            f.write("MULTI-001|T2|E|Chunk two of manufacturer evaluation.\n")

        mst_txt = os.path.join(tmpdir, "mst.txt")
        with open(mst_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|EVENT_TYPE|NUMBER_DEVICES_IN_EVENT\n")
            f.write("MULTI-001|Injury|2\n")

        db.ingest_txt(dev_txt, verbose=False)
        db.ingest_txt(txt_txt, verbose=False)
        db.ingest_txt(mst_txt, verbose=False)

        # 1. Verify count_records returns 1 (not duplicated)
        count = db.count_records(product_codes=["GAG"])
        assert count == 1

        # 2. Verify stream_records yields 1 record without duplicated narrative
        records = list(db.stream_records(product_codes=["GAG"]))
        assert len(records) == 1
        narrative = records[0].narrative_text

        # Under the old Cartesian join, "Chunk one" and "Chunk two" appeared twice each
        assert narrative.count("Chunk one of event narrative.") == 1
        assert narrative.count("Chunk two of manufacturer evaluation.") == 1

        # 3. Verify get_metadata returns all devices
        meta = db.get_metadata("MULTI-001")
        assert meta is not None
        assert "devices" in meta
        assert len(meta["devices"]) == 2
        dev_brands = [d["brand_name"] for d in meta["devices"]]
        assert "Device Main" in dev_brands
        assert "Device Secondary" in dev_brands

        db.close()


def test_mdr_catalog_includes_updates_and_chronological_order():
    """Verifies MDRCatalog resolves Add/Change update deltas and historical thru files in base -> add -> change order."""
    archives = MDRCatalog.resolve_archives(
        years=[2024],
        file_types=["mdrfoi", "device", "foitext", "patient", "problem"],
        include_updates=True,
    )
    filenames = [a.filename for a in archives]

    # Base historical/annual files
    assert f"mdrfoithru{MDRCatalog.CURRENT_YEAR - 1}.zip" in filenames
    assert "device2024.zip" in filenames
    assert "foitext2024.zip" in filenames
    assert f"patientthru{MDRCatalog.CURRENT_YEAR - 1}.zip" in filenames
    assert "foidevproblem.zip" in filenames

    # Monthly Add and Change delta files
    for expected in (
        "mdrfoiAdd.zip",
        "mdrfoiChange.zip",
        "deviceAdd.zip",
        "deviceChange.zip",
        "foitextAdd.zip",
        "foitextChange.zip",
        "patientAdd.zip",
        "patientChange.zip",
    ):
        assert expected in filenames

    # Strict base -> add -> change ordering
    role_order = {"base": 0, "add": 1, "change": 2}
    ranks = [role_order[a.role] for a in archives]
    assert ranks == sorted(ranks)

    # include_updates=False excludes Add/Change deltas
    base_only = MDRCatalog.resolve_archives(
        years=[2024],
        file_types=["mdrfoi", "device", "foitext"],
        include_updates=False,
    )
    assert all(a.role == "base" for a in base_only)
    assert not any("Add.zip" in a.filename or "Change.zip" in a.filename for a in base_only)


def test_mdr_parser_identifies_problem_and_update_files():
    """Verifies MDRParser classifies foidevproblem.txt as problem (not device) and Add/Change files properly."""
    assert MDRParser.identify_file_type("foidevproblem.txt") == "problem"
    assert MDRParser.identify_file_type("unknown.txt", "MDR_REPORT_KEY|DEVICE_PROBLEM_CODE") == "problem"
    assert MDRParser.identify_file_type("foitextAdd.txt") == "foitext"
    assert MDRParser.identify_file_type("foitextChange.txt") == "foitext"
    assert MDRParser.identify_file_type("deviceAdd.txt") == "device"
    assert MDRParser.identify_file_type("deviceChange.txt") == "device"
    assert MDRParser.identify_file_type("mdrfoiAdd.txt") == "mdrfoi"
    assert MDRParser.identify_file_type("mdrfoiChange.txt") == "mdrfoi"


def _build_zip_bytes(inner_filename: str, content: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(inner_filename, content.encode("latin-1"))
    return buf.getvalue()


def test_mdr_downloader_preserves_editions_and_reextracts_updates():
    """Verifies MDRDownloader archives each downloaded FDA edition and re-extracts updated ZIPs over stale .txt files."""
    ed1_text = "MDR_REPORT_KEY|MDR_TEXT_KEY|TEXT_TYPE_CODE|DATE_REPORT|FOI_TEXT\nR1|T1|D|08/15/2025|Initial edition text.\n"
    ed2_text = (
        "MDR_REPORT_KEY|MDR_TEXT_KEY|TEXT_TYPE_CODE|DATE_REPORT|FOI_TEXT\n"
        "R1|T1|D|08/15/2025|Initial edition text.\n"
        "R1|T2|N|09/20/2025|Follow-up narrative added in edition 2.\n"
    )
    editions_state = {
        "bytes": _build_zip_bytes("foitextChange.txt", ed1_text),
        "last_modified": "Mon, 01 Sep 2025 00:00:00 GMT",
    }

    class _FakeResponse:
        def __init__(self, payload: bytes, last_mod: str, is_head: bool):
            self._stream = io.BytesIO(b"" if is_head else payload)
            self.headers = {
                "Content-Length": str(len(payload)),
                "Last-Modified": last_mod,
            }

        def read(self, n: int = -1) -> bytes:
            return self._stream.read(n)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

    def _fake_urlopen(req, timeout=30):
        method = req.get_method() if hasattr(req, "get_method") else "GET"
        return _FakeResponse(editions_state["bytes"], editions_state["last_modified"], is_head=(method == "HEAD"))

    with tempfile.TemporaryDirectory() as tmpdir:
        downloader = MDRDownloader(download_dir=tmpdir, preserve_editions=True)
        info = MDRFileInfo(
            file_type="foitext",
            year=None,
            filename="foitextChange.zip",
            url="https://www.accessdata.fda.gov/MAUDE/ftparea/foitextChange.zip",
            role="change",
        )

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            # Sync 1: downloads edition 1, extracts, and archives snapshot
            res1 = downloader.fetch_archives_with_metadata([info], verbose=False)
            assert len(res1) == 1
            assert res1[0]["was_updated"] is True
            assert res1[0]["archive_path"] is not None
            assert os.path.exists(res1[0]["archive_path"])
            with open(res1[0]["txt_path"], "r", encoding="latin-1") as f:
                assert "Initial edition text." in f.read()

            # Sync 2 (no remote change): skips re-download and does not duplicate edition archive
            res2 = downloader.fetch_archives_with_metadata([info], verbose=False)
            assert res2[0]["was_updated"] is False
            assert len(downloader.list_editions("foitextChange.zip")) == 1

            # Remote FDA edition updates (new Last-Modified + new follow-up payload)
            editions_state["bytes"] = _build_zip_bytes("foitextChange.txt", ed2_text)
            editions_state["last_modified"] = "Wed, 01 Oct 2025 00:00:00 GMT"

            # Sync 3: downloads edition 2, preserves BOTH edition ZIPs, and re-extracts .txt
            res3 = downloader.fetch_archives_with_metadata([info], verbose=False)
            assert res3[0]["was_updated"] is True
            with open(res3[0]["txt_path"], "r", encoding="latin-1") as f:
                extracted_v2 = f.read()
            assert "Follow-up narrative added in edition 2." in extracted_v2

            editions = downloader.list_editions("foitextChange.zip")
            assert len(editions) == 2
            assert editions[0]["sha256"] != editions[1]["sha256"]
            assert os.path.exists(editions[0]["archive_path"])
            assert os.path.exists(editions[1]["archive_path"])


def test_followup_narratives_dedup_ordering_and_edition_preservation():
    """Verifies Add/Change ingestion deduplicates identical rows, orders D -> E -> N chronologically,
    and preserves revised historical editions with provenance."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = MDRDatabase(db_path=os.path.join(tmpdir, "followup.db"))

        dev_txt = os.path.join(tmpdir, "device2025.txt")
        with open(dev_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|DEVICE_SEQUENCE_NO|BRAND_NAME|DEVICE_REPORT_PRODUCT_CODE\n")
            f.write("R-FU-1|1|Stapler Pro|GAG\n")

        mst_txt = os.path.join(tmpdir, "mdrfoi.txt")
        with open(mst_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|EVENT_TYPE|DATE_RECEIVED\n")
            f.write("R-FU-1|Injury|01/20/2025\n")

        # Base annual file: initial Description (D)
        base_txt = os.path.join(tmpdir, "foitext2025.txt")
        with open(base_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|MDR_TEXT_KEY|TEXT_TYPE_CODE|PATIENT_SEQUENCE_NUMBER|DATE_REPORT|FOI_TEXT\n")
            f.write("R-FU-1|100|D|1|01/15/2025|Initial event: stapler failed to deploy staples.\n")

        # Add file repeating the exact same initial chunk (must not duplicate!)
        add_txt = os.path.join(tmpdir, "foitextAdd.txt")
        with open(add_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|MDR_TEXT_KEY|TEXT_TYPE_CODE|PATIENT_SEQUENCE_NUMBER|DATE_REPORT|FOI_TEXT\n")
            f.write("R-FU-1|100|D|1|01/15/2025|Initial event: stapler failed to deploy staples.\n")

        # Change file edition 1: arrives out of order (N before E) to verify D -> E -> N sorting
        chg_txt = os.path.join(tmpdir, "foitextChange.txt")
        with open(chg_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|MDR_TEXT_KEY|TEXT_TYPE_CODE|PATIENT_SEQUENCE_NUMBER|DATE_REPORT|FOI_TEXT\n")
            f.write("R-FU-1|200|N|1|08/20/2025|Follow-up v1: patient readmitted for bleeding.\n")
            f.write("R-FU-1|150|E|1|08/10/2025|Evaluation: returned stapler had bent firing rod.\n")

        db.ingest_txt(dev_txt, verbose=False)
        db.ingest_txt(mst_txt, verbose=False)
        db.ingest_txt(base_txt, verbose=False, edition_date="2025-08-01T00:00:00+00:00")
        db.ingest_txt(add_txt, verbose=False, edition_date="2025-08-15T00:00:00+00:00")
        db.ingest_txt(chg_txt, verbose=False, edition_date="2025-09-01T00:00:00+00:00")

        # Re-ingesting identical foitextChange.txt must skip and insert 0 duplicate rows
        assert db.ingest_txt(chg_txt, verbose=False, edition_date="2025-09-02T00:00:00+00:00") == 0

        # Change file edition 2: revises MDR_TEXT_KEY=200 and adds a later follow-up 300
        with open(chg_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|MDR_TEXT_KEY|TEXT_TYPE_CODE|PATIENT_SEQUENCE_NUMBER|DATE_REPORT|FOI_TEXT\n")
            f.write("R-FU-1|200|N|1|08/20/2025|Follow-up v2 (revised): patient readmitted and required transfusion.\n")
            f.write("R-FU-1|300|N|1|01/15/2026|Final follow-up: patient recovered without sequelae.\n")

        db.ingest_txt(chg_txt, verbose=False, edition_date="2026-02-01T00:00:00+00:00")

        # All distinct chunks & preserved historical editions are retained in D -> E -> N chronological order
        all_narrs = db.get_narratives("R-FU-1", latest_edition_only=False)
        assert len(all_narrs) == 5
        assert [n["text_type_code"] for n in all_narrs] == ["D", "E", "N", "N", "N"]
        assert [n["mdr_text_key"] for n in all_narrs] == ["100", "150", "200", "200", "300"]
        assert all_narrs[0]["is_followup"] is False
        assert all_narrs[1]["is_followup"] is True
        assert all_narrs[2]["edition_date"] == "2025-09-01T00:00:00+00:00"
        assert all_narrs[3]["edition_date"] == "2026-02-01T00:00:00+00:00"
        assert all_narrs[3]["source_file"] == "foitextChange.txt"

        # latest_edition_only=True collapses superseded revisions of the same mdr_text_key
        # while keeping every distinct follow-up narrative
        latest_narrs = db.get_narratives("R-FU-1", latest_edition_only=True)
        assert len(latest_narrs) == 4
        assert [n["mdr_text_key"] for n in latest_narrs] == ["100", "150", "200", "300"]
        assert "Follow-up v2 (revised)" in latest_narrs[2]["foi_text"]

        # Streamed record concatenates narratives in D -> E -> N order without duplicates
        rec = db.get_record("R-FU-1", latest_edition_only=True)
        assert rec is not None
        idx_d = rec.narrative_text.index("Initial event:")
        idx_e = rec.narrative_text.index("Evaluation:")
        idx_n2 = rec.narrative_text.index("Follow-up v2 (revised):")
        idx_n3 = rec.narrative_text.index("Final follow-up:")
        assert idx_d < idx_e < idx_n2 < idx_n3
        assert rec.narrative_text.count("Initial event: stapler failed to deploy staples.") == 1

        # Audit history records both editions of foitextChange.txt
        history = db.get_sync_history("foitextChange.txt")
        assert len(history) == 2
        assert history[0]["file_sha256"] != history[1]["file_sha256"]
        db.close()


def test_followup_narrative_triggers_automatic_reextraction():
    """Verifies that ingesting a new follow-up narrative automatically flags previously extracted
    reports for delta re-extraction in orchestrate_pipeline(skip_already_extracted=True)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db = MDRDatabase(db_path=os.path.join(tmpdir, "reextract.db"))
        extractor = spotlight.get_default_extractor()

        dev_txt = os.path.join(tmpdir, "device2025.txt")
        with open(dev_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|BRAND_NAME|DEVICE_REPORT_PRODUCT_CODE\nR-REEX-1|Stapler X|GAG\n")

        mst_txt = os.path.join(tmpdir, "mdrfoi.txt")
        with open(mst_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|EVENT_TYPE\nR-REEX-1|Malfunction\n")

        base_txt = os.path.join(tmpdir, "foitext2025.txt")
        with open(base_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|MDR_TEXT_KEY|TEXT_TYPE_CODE|DATE_REPORT|FOI_TEXT\n")
            f.write("R-REEX-1|10|D|08/01/2025|Stapler jammed during firing. No patient injury reported initially.\n")

        db.ingest_txt(dev_txt, verbose=False)
        db.ingest_txt(mst_txt, verbose=False)
        db.ingest_txt(base_txt, verbose=False)

        # Initial extraction
        run1 = db.orchestrate_pipeline(extractor=extractor, skip_already_extracted=True, verbose=False)
        assert run1.newly_extracted == 1
        assert db.count_records(only_unextracted=True) == 0

        # Second run with no new follow-ups: skipped
        run2 = db.orchestrate_pipeline(extractor=extractor, skip_already_extracted=True, verbose=False)
        assert run2.newly_extracted == 0

        # Follow-up narrative arrives in foitextChange.txt revealing severe clinical event
        chg_txt = os.path.join(tmpdir, "foitextChange.txt")
        with open(chg_txt, "w", encoding="latin-1") as f:
            f.write("MDR_REPORT_KEY|MDR_TEXT_KEY|TEXT_TYPE_CODE|DATE_REPORT|FOI_TEXT\n")
            f.write("R-REEX-1|20|N|09/15/2025|Follow-up: acute hemorrhage occurred and surgeon performed laparotomy.\n")

        db.ingest_txt(chg_txt, verbose=False, edition_date="2025-10-01T00:00:00+00:00")

        # Report is now automatically queued as a delta because its narrative fingerprint changed
        assert db.count_records(only_unextracted=True) == 1

        run3 = db.orchestrate_pipeline(extractor=extractor, skip_already_extracted=True, verbose=False)
        assert run3.newly_extracted == 1

        loaded = db.load_extractions()
        assert len(loaded) == 1
        assert len(loaded[0].clinical_interventions) > 0
        assert "laparotomy" in loaded[0].cleaned_narrative.lower()

        # Subsequent run skips again now that follow-up extraction is persisted
        run4 = db.orchestrate_pipeline(extractor=extractor, skip_already_extracted=True, verbose=False)
        assert run4.newly_extracted == 0
        db.close()

