"""
Experimental Distillation Teacher using Local Gemma 4 on GPU.
Extracts high-fidelity token spans, IMDRF codes, and hard negatives from MAUDE narratives
to bootstrap a large silver-standard training set for distillation.
"""

from typing import List, Optional
import json
import urllib.request
import urllib.error
import re
from pydantic import BaseModel, Field


PROMPT_TEACHER_SYSTEM = """You are an FDA regulatory medical device specialist.
Your task is to analyze medical device incident narratives (MAUDE reports) and extract clinical and mechanical findings with exact verbatim spans and IMDRF codes.

Standard IMDRF Reference Codes to Use:
Annex A (Operational Problems):
- A0401: Break / Material Break
- A040101: Fracture (Broken shaft, snapped, cracked collar)
- A0414: Material Split, Cut or Torn (Balloon burst, rupture, popped)
- A0501: Detachment of Device or Component
- A050501: Failure to Fire (Failure to actuate / staple formation failure)
- A050502: Misfire
- A0506: Mechanical Jam (Seized, stuck, jammed)
- A050702: Failure to Cut

Annex C (Manufacturing / Pre-Use):
- C0101: Missing Component
- C0202: Seal Integrity / Sterile Barrier Compromised (Torn seal, micro-breach, tyvek defect)
- C1901: Foreign Material / Particulate

Annex E (Health Effects / Adverse Events):
- E0401: Hypotension / Shock / Hemodynamic Instability
- E0506: Hemorrhage / Bleeding (Extravasation of blood, severe bleeding)
- E0604: Cardiac Perforation
- E2114: Perforation / Puncture
- E2401: Vascular Dissection (False lumen, intimal tear/flap)

Annex F (Clinical Interventions):
- F19: Surgical Intervention (Laparotomy, sternotomy)
- F1901: Surgical Revision / Revascularization
- F1903: Device Explantation / Fragment Retrieval
- F1905: Rescue / Bailout Percutaneous Stenting (Covered stent)
- F2302: Blood Product Transfusion

For each finding:
- Extract the exact `verbatim_span` quote from the narrative.
- Classify `category`.
- Identify the most specific `imdrf_code` and `imdrf_term` from the list above.
- Specify `is_negated` (true if the text states it did NOT happen, e.g. "no patient injury occurred").
- Provide 1-2 `hard_negatives`: plausible but incorrect alternative IMDRF codes that a naive keyword search might mistake this for.

Keep reasoning concise (under 100 words) and output the valid JSON findings structure directly.

Respond ONLY with valid JSON in this schema:
{
  "findings": [
    {
      "verbatim_span": "...",
      "category": "OPERATIONAL_PROBLEM | MANUFACTURING_ISSUE | ADVERSE_EVENT | CLINICAL_INTERVENTIONS | OTHER",
      "imdrf_code": "...",
      "imdrf_term": "...",
      "is_negated": false,
      "hard_negatives": ["..."]
    }
  ]
}
"""


class DistillationFinding(BaseModel):
    verbatim_span: str
    category: str
    imdrf_code: Optional[str] = ""
    imdrf_term: Optional[str] = ""
    is_negated: bool = False
    hard_negatives: List[str] = Field(default_factory=list)


class DistillationSample(BaseModel):
    mdr_report_key: str
    narrative: str
    findings: List[DistillationFinding]
    raw_response: str


class GemmaDistillationTeacher:
    """Interfaces with a local Gemma 4 instance running via Ollama on GPU."""

    def __init__(
        self,
        model_name: str = "gemma4:e4b",
        ollama_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.0,
    ):
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.temperature = temperature

    def annotate_narrative(
        self,
        narrative: str,
        mdr_report_key: str = "TEST_REPORT",
    ) -> Optional[DistillationSample]:
        """Sends a narrative to Gemma 4 and parses structured training annotations."""
        user_prompt = f"Analyze this MAUDE narrative:\n\n\"\"\"\n{narrative.strip()}\n\"\"\""

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": PROMPT_TEACHER_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "think": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": 4096,
                "num_predict": 1536,
            },
        }

        req = urllib.request.Request(
            f"{self.ollama_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data.get("message", {}).get("content", "").strip()
            if content.startswith("```"):
                content = re.sub(r"^```[a-zA-Z]*\n?", "", content)
                content = re.sub(r"\n?```$", "", content).strip()

            # Parse JSON
            parsed = json.loads(content)
            findings_raw = parsed.get("findings", [])

            findings = [
                DistillationFinding(
                    verbatim_span=f.get("verbatim_span") or "",
                    category=f.get("category") or "OTHER",
                    imdrf_code=f.get("imdrf_code") or "",
                    imdrf_term=f.get("imdrf_term") or "",
                    is_negated=bool(f.get("is_negated", False)),
                    hard_negatives=f.get("hard_negatives") or [],
                )
                for f in findings_raw
                if f.get("verbatim_span")
            ]

            return DistillationSample(
                mdr_report_key=mdr_report_key,
                narrative=narrative,
                findings=findings,
                raw_response=content,
            )
        except Exception as e:
            print(f"Distillation teacher error on {mdr_report_key}: {e}")
            return None
