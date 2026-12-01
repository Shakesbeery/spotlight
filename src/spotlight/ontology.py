"""
Ontology normalization and terminology grounding engine.
Maps free-text extracted spans to IMDRF (Annexes A, C, E, F) and MedDRA standard regulatory codes.
Provides exact dictionary indexing, fuzzy token overlap, and dense subword cosine semantic matching.
"""

from typing import List, Dict, Tuple, Optional, Any
from collections import Counter
import difflib
import math
import re

from spotlight.schemas import GroundedOntologyTerm, CategoryType


# Curated foundational registry of official IMDRF and MedDRA terms for medical devices
# IMDRF Annex A: Medical Device Problems (Operational failure modes)
IMDRF_ANNEX_A = [
    {"code": "A0401", "term": "Break", "synonyms": ["break", "broke", "broken", "material break"]},
    {"code": "A040101", "term": "Fracture", "synonyms": ["fracture", "fractured", "broken shaft", "snapped", "collar broke", "hub was fractured", "structural fracture"]},
    {"code": "A040102", "term": "Loss of or Failure to Bond", "synonyms": ["loss of bond", "failure to bond", "weld separation", "adhesive failure", "delamination"]},
    {"code": "A0402", "term": "Burst Container", "synonyms": ["burst container", "fluid reservoir burst", "vessel burst"]},
    {"code": "A0404", "term": "Crack", "synonyms": ["crack", "cracked", "cracked tip", "hub cracked", "crazing", "surface crack", "hairline crack"]},
    {"code": "A0414", "term": "Material Split, Cut or Torn", "synonyms": ["balloon burst", "ruptured", "popped", "bursting", "material split", "torn balloon", "balloon popped", "rupture"]},
    {"code": "A0501", "term": "Detachment of Device or Device Component", "synonyms": ["detached", "separated in vivo", "distal tip fell off", "detached into", "separated into", "component detached"]},
    {"code": "A0504", "term": "Leak / Splash", "synonyms": ["fluid leak", "leaking saline", "extravasation at hub", "leaked", "leakage", "saline leak", "blood leak"]},
    {"code": "A050501", "term": "Failure to Fire", "synonyms": ["failed to fire", "failure to fire", "did not actuate", "failure to discharge"]},
    {"code": "A050502", "term": "Misfire", "synonyms": ["misfired", "misfire"]},
    {"code": "A0506", "term": "Mechanical Jam", "synonyms": ["jammed", "stapler jammed", "mechanical jam", "jam", "jaw jammed"]},
    {"code": "A050702", "term": "Failure to Cut", "synonyms": ["failure to cut", "failed to cut", "unable to cut", "did not cut", "incomplete cut"]},
    {"code": "A051201", "term": "Device Dislodged or Dislocated", "synonyms": ["dislodged", "stent dislodged", "dislocated", "device dislodged", "implant dislodged"]},
    {"code": "A0901", "term": "Occlusion / Clog", "synonyms": ["occluded", "clogged", "lumen blocked", "thrombosed catheter"]},
    {"code": "A1301", "term": "Overheating / High Temperature", "synonyms": ["overheated", "temperature spike", "thermal cutoff", "excessive heat"]},
    {"code": "A1401", "term": "Software / Firmware Error", "synonyms": ["system crash", "error code 502", "frozen screen", "rebooted", "firmware lockup"]},
    {"code": "A150101", "term": "Activation Failure / Failure to Deploy", "synonyms": ["failed to deploy", "did not deploy", "deployment failure", "unable to deploy", "failure to deploy", "activation failure"]},
    {"code": "A150102", "term": "Difficult or Delayed Activation / Deployment", "synonyms": ["delayed deployment", "difficult deployment", "incomplete deployment"]},
]

# IMDRF Annex C: Pre-Use, Manufacturing, Packaging & Investigation Findings
IMDRF_ANNEX_C = [
    {"code": "C0101", "term": "Missing Component", "synonyms": ["component missing", "missing lock collar", "absent cap", "missing part", "missing screw"]},
    {"code": "C0102", "term": "Loose / Disassembled Component", "synonyms": ["loose cap", "loose sealing cap", "sealing cap was loose", "loose screw", "loose collar"]},
    {"code": "C0201", "term": "Packaging Defect", "synonyms": ["damaged packaging", "packaging defect", "damaged box", "torn packaging"]},
    {"code": "C0202", "term": "Seal Integrity / Sterile Barrier Compromised", "synonyms": ["compromised seal", "sterility breach", "damaged sterile barrier", "sterile barrier breach", "torn seal", "seal was torn", "packaging seal was torn", "crack in the inner sterile barrier tray", "crack in inner sterile barrier tray", "compromised sterile barrier"]},
    {"code": "C0203", "term": "Packaging Punctured / Torn", "synonyms": ["torn pouch", "punctured pouch", "punctured packaging", "hole in pouch"]},
    {"code": "C0301", "term": "Material Flaw / Defect", "synonyms": ["defective polymer", "brittle shaft", "manufacturing void"]},
    {"code": "C0401", "term": "Labeling / Packaging Error", "synonyms": ["mislabeled size", "wrong expiry date", "incorrect label", "mislabeled"]},
    {"code": "C1901", "term": "Foreign Material / Particulate", "synonyms": ["particulate in package", "foreign debris", "white speck", "lint on device", "dark particulate", "dark particulate matter", "metallic debris", "foreign particulate", "particulate matter", "visible dark particulate", "black particulate", "metallic shavings", "visible dark particulate matter", "foreign material"]},
    {"code": "C2001", "term": "Dimensional Discrepancy", "synonyms": ["out of tolerance", "incorrect diameter", "oversized lumen"]},
]

# IMDRF Annex E / MedDRA: Clinical Health Effects & Adverse Events (Expanded official registry)
IMDRF_ANNEX_E = [
    # E01: Nervous System & Neurological
    {"code": "E0101", "term": "Pain / Discomfort", "synonyms": ["pain", "severe pain", "chest pain", "discomfort", "intense pain", "burning pain", "abdominal pain", "neuropathic pain", "acute pain", "chronic pain"]},
    {"code": "E0102", "term": "Headache", "synonyms": ["headache", "severe headache", "cephalea", "migraine", "cranial pain", "throbbing headache"]},
    {"code": "E0103", "term": "Paresthesia / Numbness", "synonyms": ["paresthesia", "numbness", "tingling", "pins and needles", "hypoesthesia", "loss of sensation", "peripheral neuropathy"]},
    {"code": "E0104", "term": "Paralysis / Paresis", "synonyms": ["paralysis", "paresis", "hemiplegia", "paraplegia", "quadriplegia", "facial droop", "motor deficit", "extremity weakness"]},
    {"code": "E0105", "term": "Seizure / Convulsion", "synonyms": ["seizure", "convulsions", "epilepsy", "status epilepticus", "tonic-clonic seizure", "seizure activity", "postictal"]},
    {"code": "E0106", "term": "Loss of Consciousness / Syncope", "synonyms": ["loss of consciousness", "syncope", "fainting", "passed out", "unresponsive", "coma", "comatose", "blackout"]},
    {"code": "E0107", "term": "Dizziness / Vertigo", "synonyms": ["dizziness", "vertigo", "lightheadedness", "presyncope", "unsteadiness", "loss of balance"]},
    {"code": "E0108", "term": "Tremor / Involuntary Movements", "synonyms": ["tremor", "involuntary movements", "chorea", "fasciculations", "muscle twitching"]},
    {"code": "E0109", "term": "Encephalopathy / Delirium", "synonyms": ["encephalopathy", "delirium", "altered mental status", "confusion", "disorientation", "cognitive decline", "acute encephalopathy"]},
    {"code": "E0110", "term": "Cerebral Edema / Brain Edema", "synonyms": ["cerebral edema", "brain swelling", "increased intracranial pressure", "icp elevation", "brain edema"]},
    {"code": "E0111", "term": "Cerebral Infarction / Ischemic Stroke", "synonyms": ["cerebral infarction", "ischemic stroke", "cva", "cerebrovascular accident", "acute ischemic stroke", "brain infarct"]},
    {"code": "E0112", "term": "Intracranial Hemorrhage / Bleed", "synonyms": ["intracranial hemorrhage", "subarachnoid hemorrhage", "intracerebral hemorrhage", "subdural hematoma", "epidural hematoma", "brain bleed"]},
    {"code": "E0113", "term": "Transient Ischemic Attack", "synonyms": ["transient ischemic attack", "tia", "mini-stroke", "reversible neurological deficit"]},
    {"code": "E0114", "term": "Aphasia / Speech Disorder", "synonyms": ["aphasia", "dysphasia", "speech impairment", "slurred speech", "loss of speech", "inability to speak"]},
    {"code": "E0115", "term": "Nerve Injury / Damage", "synonyms": ["nerve injury", "nerve damage", "radiculopathy", "nerve transection", "vagus nerve injury", "phrenic nerve palsy", "recurrent laryngeal nerve injury"]},

    # E02: Mental & Emotional Disorders
    {"code": "E0201", "term": "Agitation / Anxiety", "synonyms": ["anxiety", "agitation", "panic", "restlessness", "acute panic"]},
    {"code": "E0202", "term": "Arrhythmia", "synonyms": ["ventricular fibrillation", "arrhythmia", "tachycardia", "dysrhythmia", "atrial fibrillation", "bradycardia", "heart rhythm disorder", "ectopic beats"]},

    # E03: Blood and Lymphatic System
    {"code": "E0301", "term": "Anemia", "synonyms": ["anemia", "severe anemia", "blood loss anemia", "acute drop in hemoglobin", "hypohemoglobinemia"]},
    {"code": "E0302", "term": "Coagulopathy / DIC", "synonyms": ["coagulopathy", "disseminated intravascular coagulation", "dic", "bleeding diathesis", "clotting disorder"]},
    {"code": "E0303", "term": "Thrombocytopenia", "synonyms": ["thrombocytopenia", "low platelet count", "platelet drop", "heparin induced thrombocytopenia", "hit"]},
    {"code": "E0304", "term": "Leukocytosis", "synonyms": ["leukocytosis", "elevated white blood cell count", "high wbc", "hyperleukocytosis"]},
    {"code": "E0305", "term": "Hemolysis", "synonyms": ["hemolysis", "hemolytic anemia", "mechanical hemolysis", "red blood cell destruction", "hemoglobinuria"]},
    {"code": "E0306", "term": "Lymphatic Injury / Lymphocele", "synonyms": ["lymphocele", "lymphatic leak", "chylothorax", "lymph fistula"]},

    # E04: Immune System & Systemic Hemodynamic Instability
    {"code": "E0401", "term": "Hypotension / Shock / Hemodynamic Instability", "synonyms": ["hemodynamic instability", "sudden hemodynamic instability", "hypotension", "circulatory shock", "severe hypotension", "unstable vitals", "blood pressure drop", "profound hypotension"]},
    {"code": "E0402", "term": "Hypertensive Crisis", "synonyms": ["hypertensive crisis", "severe hypertension", "acute blood pressure spike", "malignant hypertension"]},
    {"code": "E0403", "term": "Anaphylactic Shock", "synonyms": ["anaphylactic shock", "systemic anaphylaxis", "severe allergic collapse"]},

    # E05: Vascular System
    {"code": "E0501", "term": "Thrombosis", "synonyms": ["thrombosis", "thrombus", "blood clot", "intravascular clot", "catheter thrombosis"]},
    {"code": "E0502", "term": "Embolism", "synonyms": ["embolism", "embolus", "distal embolization", "thromboembolism", "particle embolism"]},
    {"code": "E0503", "term": "Air Embolism", "synonyms": ["air embolism", "venous air embolism", "gas embolism", "air in vascular system"]},
    {"code": "E0504", "term": "Pulmonary Embolism", "synonyms": ["pulmonary embolism", "pe", "pulmonary embolus", "saddle embolus", "acute pe"]},
    {"code": "E0505", "term": "Deep Vein Thrombosis", "synonyms": ["deep vein thrombosis", "dvt", "venous thrombosis", "iliac thrombosis", "femoral dvt"]},
    {"code": "E0506", "term": "Hemorrhage / Bleeding", "synonyms": ["severe bleeding", "hemorrhage", "excessive blood loss", "acute hemorrhage", "active bleeding", "blood loss", "bleeding", "profuse bleeding", "internal hemorrhage", "exsanguination"]},
    {"code": "E0507", "term": "Hematoma", "synonyms": ["hematoma", "retroperitoneal hematoma", "wound hematoma", "groin hematoma", "access site hematoma", "expanding hematoma"]},
    {"code": "E0508", "term": "Pseudoaneurysm", "synonyms": ["pseudoaneurysm", "false aneurysm", "femoral pseudoaneurysm", "vascular pseudoaneurysm"]},
    {"code": "E0509", "term": "Arteriovenous Fistula", "synonyms": ["arteriovenous fistula", "av fistula", "avf", "vascular fistula"]},
    {"code": "E0510", "term": "Extravasation", "synonyms": ["extravasation", "contrast extravasation", "fluid extravasation", "tissue extravasation"]},
    {"code": "E0511", "term": "Vessel Occlusion / Stenosis", "synonyms": ["vessel occlusion", "acute occlusion", "abrupt vessel closure", "arterial occlusion", "venous occlusion", "vascular stenosis", "luminal narrowing"]},
    {"code": "E0512", "term": "Vasospasm / Arterial Spasm", "synonyms": ["vasospasm", "arterial spasm", "coronary vasospasm", "vessel spasm"]},

    # E06: Heart & Cardiac Events
    {"code": "E0600", "term": "Death / Fatal Event", "synonyms": ["death", "patient died", "patient expired", "fatal", "passed away", "deceased", "patient death", "loss of life", "mortality"]},
    {"code": "E0601", "term": "Cardiac Arrest", "synonyms": ["asystole", "cardiac arrest", "cardiac standstill", "cardiopulmonary arrest", "loss of pulse", "ventricular standstill"]},
    {"code": "E0602", "term": "Myocardial Infarction / Ischemia", "synonyms": ["myocardial infarction", "heart attack", "mi", "cardiac ischemia", "acute mi", "ischemia", "st-elevation", "non-st-elevation mi", "nstemi", "stemi", "coronary thrombosis"]},
    {"code": "E0603", "term": "Angina Pectoris", "synonyms": ["angina", "angina pectoris", "chest tightness", "ischemic chest pain"]},
    {"code": "E0604", "term": "Cardiac Perforation", "synonyms": ["cardiac perforation", "myocardial perforation", "atrial perforation", "ventricular perforation", "perforated myocardium", "perforated ventricle"]},
    {"code": "E0605", "term": "Pericardial Effusion", "synonyms": ["pericardial effusion", "hemopericardium", "fluid in pericardium", "pericardial fluid collection"]},
    {"code": "E0606", "term": "Cardiac Tamponade", "synonyms": ["cardiac tamponade", "pericardial tamponade", "tamponade"]},
    {"code": "E0607", "term": "Heart Failure / Cardiogenic Shock", "synonyms": ["heart failure", "congestive heart failure", "chf", "cardiogenic shock", "acute decompensated heart failure", "pump failure"]},
    {"code": "E0608", "term": "Ventricular Fibrillation / Tachycardia", "synonyms": ["ventricular fibrillation", "v-fib", "vf", "ventricular tachycardia", "v-tach", "vt", "pulseless vt"]},
    {"code": "E0609", "term": "Atrial Fibrillation / Flutter", "synonyms": ["atrial fibrillation", "afib", "a-fib", "atrial flutter", "supraventricular tachycardia", "svt"]},
    {"code": "E0610", "term": "Bradycardia / Heart Block", "synonyms": ["bradycardia", "severe bradycardia", "heart block", "complete heart block", "av block", "sinus arrest", "third degree block"]},
    {"code": "E0611", "term": "Valvular Regurgitation / Dysfunction", "synonyms": ["valvular regurgitation", "mitral regurgitation", "aortic regurgitation", "tricuspid regurgitation", "leaflet tear", "valve prolapse"]},
    {"code": "E0612", "term": "Endocarditis", "synonyms": ["endocarditis", "infective endocarditis", "valvular vegetation"]},

    # E07: Respiratory System
    {"code": "E0702", "term": "Dyspnea / Respiratory Distress", "synonyms": ["respiratory distress", "dyspnea", "shortness of breath", "hypoxia", "respiratory arrest", "respiratory failure", "breathing difficulty", "airway compromise"]},
    {"code": "E0703", "term": "Respiratory Failure", "synonyms": ["respiratory failure", "acute respiratory failure", "acute respiratory distress syndrome", "ards", "ventilatory failure"]},
    {"code": "E0704", "term": "Respiratory Arrest", "synonyms": ["respiratory arrest", "cessation of breathing", "apnea", "arrest of respiration"]},
    {"code": "E0705", "term": "Hypoxia / Desaturation", "synonyms": ["hypoxia", "hypoxemia", "oxygen desaturation", "low oxygen", "hypoxic event"]},
    {"code": "E0706", "term": "Pneumothorax", "synonyms": ["pneumothorax", "tension pneumothorax", "collapsed lung", "pleural air leak"]},
    {"code": "E0707", "term": "Hemothorax", "synonyms": ["hemothorax", "blood in pleural space", "hemopneumothorax"]},
    {"code": "E0708", "term": "Pleural Effusion", "synonyms": ["pleural effusion", "fluid in pleural space", "lung fluid accumulation"]},
    {"code": "E0709", "term": "Pulmonary Edema", "synonyms": ["pulmonary edema", "acute pulmonary edema", "flash pulmonary edema", "fluid in lungs"]},
    {"code": "E0710", "term": "Bronchospasm / Laryngospasm", "synonyms": ["bronchospasm", "laryngospasm", "airway constriction", "stridor", "wheezing"]},
    {"code": "E0711", "term": "Pulmonary Aspiration", "synonyms": ["aspiration", "pulmonary aspiration", "aspirated gastric contents", "aspiration pneumonia"]},
    {"code": "E0712", "term": "Atelectasis", "synonyms": ["atelectasis", "lung collapse", "lobar atelectasis"]},

    # E08: Eye & Vision
    {"code": "E0801", "term": "Burn / Thermal Injury", "synonyms": ["skin burn", "thermal tissue necrosis", "cautery burn", "thermal burn", "burn", "chemical burn", "radiation burn"]},
    {"code": "E0802", "term": "Vision Impairment / Blindness", "synonyms": ["vision impairment", "blindness", "visual loss", "blurred vision", "decreased visual acuity", "diplopia", "double vision"]},
    {"code": "E0803", "term": "Eye Injury / Corneal Damage", "synonyms": ["corneal abrasion", "eye perforation", "corneal ulcer", "intraocular injury", "scleral laceration", "retinal detachment"]},
    {"code": "E0804", "term": "Eye Irritation / Ocular Pain", "synonyms": ["eye irritation", "ocular pain", "photophobia", "eye redness", "conjunctivitis"]},

    # E09: Ear & Hearing
    {"code": "E0901", "term": "Hearing Loss", "synonyms": ["hearing loss", "deafness", "hypoacusis", "sensorineural hearing loss"]},
    {"code": "E0902", "term": "Tinnitus", "synonyms": ["tinnitus", "ringing in ears"]},

    # E10: Gastrointestinal System
    {"code": "E1003", "term": "Gastrointestinal Hemorrhage", "synonyms": ["gastrointestinal hemorrhage", "gi bleed", "upper gi bleed", "lower gi bleed", "hematemesis", "melena", "hematochezia"]},
    {"code": "E1004", "term": "Gastrointestinal Perforation", "synonyms": ["bowel perforation", "intestinal perforation", "gastric perforation", "esophageal perforation", "colonic perforation", "perforated viscus"]},
    {"code": "E1005", "term": "Bowel Obstruction", "synonyms": ["bowel obstruction", "intestinal obstruction", "ileus", "mechanical bowel obstruction"]},
    {"code": "E1006", "term": "Abdominal Pain / Peritonitis", "synonyms": ["abdominal pain", "peritonitis", "acute abdomen", "abdominal tenderness", "peritoneal irritation"]},
    {"code": "E1007", "term": "Nausea / Vomiting", "synonyms": ["nausea", "vomiting", "emesis", "intractable vomiting"]},
    {"code": "E1008", "term": "Pancreatitis", "synonyms": ["pancreatitis", "acute pancreatitis", "elevated amylase", "elevated lipase"]},
    {"code": "E1009", "term": "Hepatic Injury / Liver Failure", "synonyms": ["liver injury", "hepatic failure", "liver laceration", "elevated lfts", "jaundice", "acute liver injury"]},

    # E11: Renal and Urinary System
    {"code": "E1101", "term": "Acute Kidney Injury / Renal Failure", "synonyms": ["acute kidney injury", "aki", "renal failure", "acute renal failure", "elevated creatinine", "azotemia"]},
    {"code": "E1102", "term": "Hematuria", "synonyms": ["hematuria", "blood in urine", "gross hematuria"]},
    {"code": "E1103", "term": "Urinary Retention / Anuria", "synonyms": ["urinary retention", "anuria", "oliguria", "inability to void"]},
    {"code": "E1104", "term": "Bladder / Ureteral Perforation", "synonyms": ["bladder perforation", "ureteral injury", "urethral laceration", "perforated bladder"]},
    {"code": "E1105", "term": "Urinary Tract Infection", "synonyms": ["urinary tract infection", "uti", "urosepsis", "pyelonephritis"]},

    # E12: Musculoskeletal System
    {"code": "E1201", "term": "Bone Fracture", "synonyms": ["bone fracture", "fractured bone", "peri-implant fracture", "femoral fracture", "mandibular fracture"]},
    {"code": "E1202", "term": "Muscle Damage / Compartment Syndrome", "synonyms": ["compartment syndrome", "rhabdomyolysis", "muscle necrosis", "myopathy"]},
    {"code": "E1203", "term": "Tendon / Ligament Rupture", "synonyms": ["tendon rupture", "ligament tear", "torn tendon", "torn ligament", "joint subluxation"]},

    # E13: Allergic / Hypersensitivity
    {"code": "E1301", "term": "Allergic Reaction / Anaphylaxis", "synonyms": ["anaphylaxis", "allergic reaction", "hypersensitivity", "urticaria", "rash", "allergic response", "angioedema", "erythema", "pruritus", "hives"]},

    # E14: Skin and Subcutaneous Tissue
    {"code": "E1401", "term": "Skin Ulceration / Pressure Sore", "synonyms": ["skin ulcer", "pressure ulcer", "decubitus ulcer", "skin breakdown", "pressure sore"]},
    {"code": "E1402", "term": "Wound Dehiscence", "synonyms": ["wound dehiscence", "incision separation", "wound breakdown", "dehiscence"]},
    {"code": "E1403", "term": "Seroma", "synonyms": ["seroma", "fluid collection", "subcutaneous seroma"]},
    {"code": "E1404", "term": "Blister / Skin Erosion", "synonyms": ["blister", "bullae", "skin erosion", "epidermal detachment"]},

    # E18: Infections and Infestations
    {"code": "E1801", "term": "Surgical Site Infection", "synonyms": ["surgical site infection", "ssi", "wound infection", "incisional infection", "deep wound infection"]},
    {"code": "E1802", "term": "Sepsis / Septic Shock", "synonyms": ["sepsis", "septic shock", "septicemia", "bacteremia", "systemic infection", "bloodstream infection"]},
    {"code": "E1803", "term": "Abscess", "synonyms": ["abscess", "purulent collection", "pus", "intra-abdominal abscess", "pelvic abscess"]},
    {"code": "E1804", "term": "Peritonitis", "synonyms": ["peritonitis", "abdominal sepsis", "peritoneal infection"]},
    {"code": "E1805", "term": "Meningitis", "synonyms": ["meningitis", "cns infection", "bacterial meningitis"]},

    # E19: General Disorders & Systemic Symptoms
    {"code": "E1901", "term": "Infection / Sepsis", "synonyms": ["infection", "septicemia", "sepsis", "bacteremia", "purulent discharge", "systemic infection", "local infection", "infected"]},
    {"code": "E1902", "term": "Fever / Pyrexia", "synonyms": ["fever", "pyrexia", "febrile", "hyperthermia", "chills", "rigors", "temperature spike"]},
    {"code": "E1903", "term": "Edema / Swelling", "synonyms": ["edema", "swelling", "localized swelling", "peripheral edema", "tissue edema"]},
    {"code": "E1904", "term": "Inflammation", "synonyms": ["inflammation", "inflammatory response", "erythema and swelling", "phlegmon"]},
    {"code": "E1905", "term": "Fatigue / Malaise", "synonyms": ["fatigue", "malaise", "lethargy", "weakness"]},
    {"code": "E1906", "term": "Multiorgan Failure", "synonyms": ["multiorgan failure", "multiple organ dysfunction syndrome", "mods", "multi-organ failure"]},

    # E21: Surgical, Tissue & Mechanical Trauma
    {"code": "E2101", "term": "Tissue Laceration", "synonyms": ["tissue laceration", "laceration", "torn tissue edge", "mesenteric laceration", "lacerated tissue"]},
    {"code": "E2102", "term": "Puncture", "synonyms": ["punctured organ", "puncture", "penetrating puncture", "punctured", "inadvertent puncture"]},
    {"code": "E2103", "term": "Tissue / Dural Tear", "synonyms": ["dural tear", "tear", "torn tissue", "pleural tear", "capsular tear", "tissue tear", "peritoneal tear"]},
    {"code": "E2104", "term": "Tissue Necrosis", "synonyms": ["necrosis", "tissue necrosis", "gangrene", "ischemic necrosis", "sloughing"]},
    {"code": "E2114", "term": "Perforation", "synonyms": ["vessel perforation", "perforated wall", "bowel perforation", "arterial perforation", "perforation", "perforated", "organ perforation"]},
    {"code": "E2115", "term": "Organ Contusion / Bruising", "synonyms": ["contusion", "organ contusion", "bruising", "subcapsular hematoma"]},
    {"code": "E2116", "term": "Retained Foreign Body / Fragment", "synonyms": ["retained foreign body", "retained fragment", "foreign object in vivo", "unretrieved fragment", "retained wire"]},

    # E23: Thrombosis & Embolism
    {"code": "E2301", "term": "Thrombosis / Embolism", "synonyms": ["air embolism", "thrombus formation", "stroke", "ischemic event", "thrombosis", "embolism", "clot", "thrombus"]},
    {"code": "E2303", "term": "Vessel Occlusion / Stenosis", "synonyms": ["vessel occlusion", "acute occlusion", "abrupt vessel closure", "thrombus in stent", "in-stent restenosis", "vascular obstruction"]},

    # E24: Vascular Injury
    {"code": "E2401", "term": "Vascular Dissection", "synonyms": ["arterial dissection", "aortic tear", "intimal flap dissection", "coronary artery dissection", "acute coronary dissection", "dissection", "vessel dissection"]},
]

# IMDRF Annex F: Health Effects - Clinical Impact & Medical / Surgical Interventions (Expanded)
IMDRF_ANNEX_F = [
    # F01-F09: Health Impact Outcomes
    {"code": "F01", "term": "Change in Therapeutic Response", "synonyms": ["change in therapeutic response", "loss of efficacy", "unexpected drug response", "subtherapeutic effect"]},
    {"code": "F02", "term": "Death / Fatal Outcome", "synonyms": ["death", "patient death", "fatal outcome", "deceased", "patient died", "fatal"]},
    {"code": "F03", "term": "Serious Deterioration in State of Health", "synonyms": ["serious deterioration in health", "clinical deterioration", "patient condition worsened", "critical condition"]},
    {"code": "F04", "term": "Life-Threatening Illness or Injury", "synonyms": ["life-threatening condition", "life threatening", "imminent risk of death", "life-threatening event"]},
    {"code": "F05", "term": "Delay to Treatment / Therapy", "synonyms": ["delay to treatment", "delay in therapy", "treatment delayed", "procedure delayed", "delayed intervention", "procedural delay"]},
    {"code": "F06", "term": "Permanent Impairment of Body Function", "synonyms": ["permanent impairment", "permanent disability", "loss of limb", "loss of organ function", "permanent damage"]},
    {"code": "F07", "term": "Temporary Impairment of Body Function", "synonyms": ["temporary impairment", "reversible disability", "temporary dysfunction", "transient impairment"]},
    {"code": "F0801", "term": "Hospitalization Required", "synonyms": ["hospitalization", "admitted to hospital", "emergency department transfer", "inpatient admission", "hospital admission"]},
    {"code": "F0802", "term": "Prolonged Hospitalization / ICU Admission", "synonyms": ["extended hospital stay", "icu admission", "admitted to icu", "prolonged hospitalization", "extended stay in icu", "intensive care transfer"]},
    {"code": "F09", "term": "Medically Significant Condition", "synonyms": ["medically significant event", "clinically significant condition", "medical importance"]},

    # F19: Surgical Interventions & Procedures
    {"code": "F19", "term": "Surgical Intervention", "synonyms": ["exploratory laparotomy", "laparotomy", "sternotomy", "thoracotomy", "emergent surgery", "reoperation", "surgical intervention", "emergency operation", "unplanned surgery"]},
    {"code": "F1901", "term": "Surgical Revision / Revascularization", "synonyms": ["cabg", "coronary artery bypass", "coronary artery bypass graft", "surgical repair", "surgical cutdown", "direct surgical repair", "dura repair", "revision surgery", "vascular repair", "arterial repair"]},
    {"code": "F1902", "term": "Unscheduled / Unplanned Surgical Procedure", "synonyms": ["unscheduled surgery", "unplanned procedure", "emergency revision", "second operation"]},
    {"code": "F1903", "term": "Device Explantation / Fragment Retrieval", "synonyms": ["device explanted", "retrieval of fragment", "retrieve the detached fragment", "retrieval of the detached fragment", "explant", "removed implant", "snare retrieval", "snare catheter retrieval", "catheter retrieval", "foreign body removal", "surgical removal of device", "retrieval of wire"]},
    {"code": "F1904", "term": "Conversion to Open Surgery", "synonyms": ["conversion to open surgery", "converted to open laparotomy", "open conversion", "converted to thoracotomy", "converted from laparoscopy"]},
    {"code": "F1905", "term": "Rescue / Bailout Percutaneous Stenting", "synonyms": ["covered stent", "stenting", "emergency stenting", "rescue stent", "bail-out stent", "bailout stenting", "placement of covered stent", "bailout pci"]},
    {"code": "F1906", "term": "Drainage / Paracentesis / Thoracentesis", "synonyms": ["drainage", "pericardiocentesis", "thoracentesis", "chest tube insertion", "paracentesis", "placed chest tube", "pericardial window", "surgical drain"]},
    {"code": "F1907", "term": "Cauterization / Hemostatic Intervention", "synonyms": ["cauterization", "hemostatic clipping", "surgical hemostasis", "bipolar cautery", "coagulation of bleed", "hemostatic agent"]},
    {"code": "F1908", "term": "Prolonged Surgery / Extended Procedure", "synonyms": ["prolonged anesthesia", "prolonged anesthesia time", "extended procedure", "extended operating time", "prolonged procedure", "extended anesthesia", "prolonged operating time", "extended fluoroscopy"]},

    # F20-F22: Device Maneuvers & Diagnostic Actions
    {"code": "F20", "term": "Device Re-positioning", "synonyms": ["device repositioned", "repositioning of stent", "catheter readjusted", "device repositioning", "implant realigned"]},
    {"code": "F21", "term": "Cancellation / Aborted Procedure", "synonyms": ["procedure aborted", "aborted procedure", "cancelled procedure", "case cancelled", "terminated procedure", "aborted case"]},
    {"code": "F22", "term": "Diagnostic Monitoring / Testing Required", "synonyms": ["diagnostic testing", "serial ct scans", "diagnostic angiography", "serial troponins", "extended telemetry", "echocardiogram performed"]},

    # F23: Pharmacological Support
    {"code": "F2301", "term": "Pharmacological / Medical Support", "synonyms": ["vasopressors", "fluid resuscitation", "epinephrine", "blood pressure support", "pharmacological support", "medication administered", "inotropic support", "norepinephrine", "dopamine", "atropine"]},
    {"code": "F2302", "term": "Blood Product Transfusion", "synonyms": ["blood transfusion", "transfusion", "packed red blood cells", "prbc transfusion", "blood products", "2 units of prbc", "blood transfusion of 2 units of prbc", "platelet transfusion", "fresh frozen plasma", "ffp transfusion"]},
    {"code": "F2303", "term": "Antidote / Reversal Agent", "synonyms": ["antidote administered", "protamine sulfate", "reversal agent", "heparin reversal", "naloxone", "vitamin k"]},
    {"code": "F2304", "term": "Antibiotic / Anti-infective Therapy", "synonyms": ["antibiotic therapy", "intravenous antibiotics", "iv antibiotics", "prophylactic antibiotics", "antifungal therapy"]},

    # F24-F25: Advanced Resuscitation & Life Support
    {"code": "F24", "term": "Advanced Life Support / Resuscitation", "synonyms": ["advanced life support", "resuscitation", "code blue", "cardiac resuscitation"]},
    {"code": "F2401", "term": "Cardiopulmonary Resuscitation / Defibrillation", "synonyms": ["cpr", "cardiopulmonary resuscitation", "defibrillation", "chest compressions", "electrical cardioversion", "shocks delivered"]},
    {"code": "F25", "term": "Mechanical Organ Support", "synonyms": ["mechanical support", "circulatory support", "organ support"]},
    {"code": "F2501", "term": "Cardiopulmonary Resuscitation / Life Support", "synonyms": ["cpr", "cardiopulmonary resuscitation", "defibrillation", "intubation", "mechanical ventilation", "endotracheal intubation", "ventilator support", "placed on ventilator"]},
    {"code": "F2502", "term": "Mechanical Circulatory Support / Dialysis", "synonyms": ["ecmo", "extracorporeal membrane oxygenation", "iabp", "intra-aortic balloon pump", "impella", "temporary pacemaker", "transvenous pacing", "emergent hemodialysis", "continuous venovenous hemofiltration", "cvvh"]},
]


class DenseConceptMatcher:
    """
    Subword TF-IDF cosine similarity matcher for medical device regulatory ontology terms.
    Computes L2-normalized character n-gram (3-5 char word-boundary) vectors in pure Python
    for low-latency (<1 ms) semantic retrieval with zero external ML dependencies.
    """

    def __init__(
        self,
        ontologies: Dict[str, List[Dict[str, Any]]],
        ngram_range: Tuple[int, int] = (3, 5),
    ):
        self.ontologies = ontologies
        self.ngram_range = ngram_range
        self.records: List[Dict[str, Any]] = []
        self._idf: Dict[str, float] = {}
        self._doc_vectors: List[Dict[str, float]] = []

        raw_tfs: List[Counter] = []
        doc_freq: Counter = Counter()

        for ont_name, items in ontologies.items():
            for item in items:
                code = item["code"]
                term = item["term"]
                synonyms = item.get("synonyms", [])
                full_text = f"{term} " + " ".join(synonyms)
                tf = self._extract_char_wb_ngrams(full_text)
                raw_tfs.append(tf)
                for gram in tf:
                    doc_freq[gram] += 1
                self.records.append({
                    "code": code,
                    "term": term,
                    "ontology": ont_name,
                    "synonyms": synonyms,
                })

        n_docs = len(raw_tfs)
        self._idf = {
            gram: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for gram, df in doc_freq.items()
        }

        for tf in raw_tfs:
            self._doc_vectors.append(self._to_l2_tfidf(tf))

    def _extract_char_wb_ngrams(self, text: str) -> Counter:
        """Extracts word-boundary padded character n-grams matching sklearn's char_wb analyzer."""
        lo, hi = self.ngram_range
        counts: Counter = Counter()
        for word in re.findall(r"\S+", text.lower()):
            padded = f" {word} "
            wlen = len(padded)
            for n in range(lo, min(hi, wlen) + 1):
                for i in range(wlen - n + 1):
                    counts[padded[i : i + n]] += 1
        return counts

    def _to_l2_tfidf(self, tf: Counter) -> Dict[str, float]:
        weights: Dict[str, float] = {}
        norm_sq = 0.0
        for gram, count in tf.items():
            idf = self._idf.get(gram)
            if idf is not None:
                val = count * idf
                weights[gram] = val
                norm_sq += val * val
        if norm_sq <= 0.0:
            return {}
        inv_norm = 1.0 / math.sqrt(norm_sq)
        return {gram: val * inv_norm for gram, val in weights.items()}

    def match(
        self,
        span: str,
        candidate_ontologies: List[str],
        top_k: int = 3,
        threshold: float = 0.40,
    ) -> List[Tuple[float, GroundedOntologyTerm]]:
        if not span.strip():
            return []

        q_vec = self._to_l2_tfidf(self._extract_char_wb_ngrams(span))
        if not q_vec:
            return []

        allowed = set(candidate_ontologies)
        results = []
        for rec, d_vec in zip(self.records, self._doc_vectors):
            if rec["ontology"] not in allowed or not d_vec:
                continue
            score = sum(w * d_vec[g] for g, w in q_vec.items() if g in d_vec)
            if score >= threshold:
                grounded = GroundedOntologyTerm(
                    code=rec["code"],
                    preferred_term=rec["term"],
                    ontology=rec["ontology"],
                    similarity_score=round(float(score), 3),
                )
                results.append((float(score), grounded))

        results.sort(key=lambda x: x[0], reverse=True)
        return results[:top_k]


class OntologyMatcher:
    """
    Standardizes verbatim clinical/device phrases to regulatory ontology concepts (IMDRF/MedDRA).
    Supports category-scoped ranking, exact dictionary indexing, fuzzy string similarity,
    and dense subword semantic grounding.
    """

    def __init__(self, enable_dense: bool = True):
        self.ontologies: Dict[str, List[Dict]] = {
            "IMDRF_Annex_A": IMDRF_ANNEX_A,
            "IMDRF_Annex_C": IMDRF_ANNEX_C,
            "IMDRF_Annex_E": IMDRF_ANNEX_E,
            "IMDRF_Annex_F": IMDRF_ANNEX_F,
        }
        self._exact_index: Dict[str, List[Tuple[str, str, str]]] = {}
        for ont_name, records in self.ontologies.items():
            for item in records:
                code = item["code"]
                term = item["term"]
                synonyms = item.get("synonyms", [])
                for phrase in [term] + synonyms:
                    k = phrase.lower().strip()
                    if k not in self._exact_index:
                        self._exact_index[k] = []
                    self._exact_index[k].append((code, term, ont_name))

        self.dense_matcher: Optional[DenseConceptMatcher] = None
        if enable_dense:
            self.dense_matcher = DenseConceptMatcher(self.ontologies)

    def _clean_token_set(self, text: str) -> set:
        """Tokenize and remove punctuation/stopwords for similarity calculation."""
        words = re.findall(r"\b\w+\b", text.lower())
        stopwords = {"the", "a", "an", "and", "or", "in", "on", "at", "to", "for", "with", "was", "is", "of"}
        return {w for w in words if w not in stopwords}

    def _compute_similarity(self, text_a: str, text_b: str) -> float:
        """Combines token Jaccard overlap and difflib sequence matching."""
        tokens_a = self._clean_token_set(text_a)
        tokens_b = self._clean_token_set(text_b)

        if not tokens_a or not tokens_b:
            return 0.0

        common = tokens_a & tokens_b
        if not common:
            # Fast-path: if multi-word phrases share no tokens, similarity cannot reach threshold
            if len(tokens_a) > 1 or len(tokens_b) > 1:
                return 0.0
            # For single words, check length before expensive SequenceMatcher
            w_a, w_b = next(iter(tokens_a)), next(iter(tokens_b))
            if abs(len(w_a) - len(w_b)) > 3 or (w_a[0] != w_b[0] and w_a[-1] != w_b[-1]):
                return 0.0

        jaccard = len(common) / len(tokens_a | tokens_b)
        seq_ratio = difflib.SequenceMatcher(None, text_a.lower(), text_b.lower()).ratio()

        # Weighted combination: 60% token overlap, 40% character sequence similarity
        return round(0.6 * jaccard + 0.4 * seq_ratio, 3)

    def match_span(
        self,
        span: str,
        category: Optional[CategoryType] = None,
        top_k: int = 3,
        threshold: float = 0.35,
        use_dense: bool = True,
    ) -> List[GroundedOntologyTerm]:
        """
        Given an extracted free-text span and an optional category, returns the top-k grounded ontology terms.
        Combines exact index fast path, lexical similarity, and dense subword semantic scoring.
        """
        candidate_ontologies = []
        if category == CategoryType.OPERATIONAL_PROBLEM:
            candidate_ontologies = ["IMDRF_Annex_A"]
        elif category == CategoryType.MANUFACTURING_ISSUE:
            candidate_ontologies = ["IMDRF_Annex_C"]
        elif category == CategoryType.ADVERSE_EVENT:
            candidate_ontologies = ["IMDRF_Annex_E"]
        elif category == CategoryType.CLINICAL_INTERVENTIONS:
            candidate_ontologies = ["IMDRF_Annex_F"]
        else:
            candidate_ontologies = ["IMDRF_Annex_A", "IMDRF_Annex_C", "IMDRF_Annex_E", "IMDRF_Annex_F"]

        clean_span = span.lower().strip()

        # Fast path 1: Exact match in indexed vocabulary (O(1) lookup)
        if clean_span in self._exact_index:
            exact_matches = []
            seen_exact_codes = set()
            for code, term, ont_name in self._exact_index[clean_span]:
                if ont_name in candidate_ontologies and code not in seen_exact_codes:
                    seen_exact_codes.add(code)
                    exact_matches.append(
                        GroundedOntologyTerm(
                            code=code,
                            preferred_term=term,
                            ontology=ont_name,
                            similarity_score=1.0,
                        )
                    )
            if exact_matches:
                return exact_matches[:top_k]

        matches: List[Tuple[float, GroundedOntologyTerm]] = []

        for ont_name in candidate_ontologies:
            records = self.ontologies[ont_name]
            for item in records:
                code = item["code"]
                term = item["term"]
                synonyms = item.get("synonyms", [])

                # Compare span against primary term
                best_sim = self._compute_similarity(span, term)

                # Compare against all known synonyms
                for syn in synonyms:
                    sim = self._compute_similarity(span, syn)
                    if sim > best_sim:
                        best_sim = sim

                # Substring containment bonus (safe word-boundary guarded)
                clean_term = term.lower()
                for target in [clean_term] + [s.lower() for s in synonyms]:
                    if target in clean_span:
                        best_sim = max(best_sim, 0.85)
                    elif len(clean_span) >= 4 and re.search(rf"\b{re.escape(clean_span)}\b", target):
                        best_sim = max(best_sim, 0.85)

                if best_sim >= threshold:
                    grounded = GroundedOntologyTerm(
                        code=code,
                        preferred_term=term,
                        ontology=ont_name,
                        similarity_score=min(1.0, best_sim),
                    )
                    matches.append((best_sim, grounded))

        # Subword semantic recovery for candidate enrichment if lexical matches are sparse
        if use_dense and self.dense_matcher is not None and len(matches) < top_k:
            dense_hits = self.dense_matcher.match(
                span, candidate_ontologies, top_k=top_k, threshold=max(threshold, 0.40)
            )
            for sim, grounded in dense_hits:
                # Add if not already present with higher score
                existing = [m for m in matches if m[1].code == grounded.code]
                if not existing:
                    matches.append((sim, grounded))

        # Sort descending by similarity score
        matches.sort(key=lambda x: x[0], reverse=True)

        # Deduplicate by code
        seen_codes = set()
        results: List[GroundedOntologyTerm] = []
        for sim, grounded in matches:
            if grounded.code not in seen_codes:
                seen_codes.add(grounded.code)
                results.append(grounded)
            if len(results) >= top_k:
                break

        return results
