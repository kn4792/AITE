import re
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer

# ============ PATHS ============
REVIEWS_PATH  = Path("data/raw/all_reviews.csv")          # columns: job_title, pros, cons, etc.
ONET_PATH     = Path("data/All_Occupations.xlsx")         # sheet: All Occupations (Code, Occupation)
AIOE_PATH     = Path("data/AIOE and AIIE.xlsx")           # contains SOC Code + Language Modeling AIOE

OUT_REVIEWS   = Path("data/processed/reviews_with_soc_aioe.csv")
OUT_MAPPING   = Path("data/processed/jobtitle_to_soc_mapping.csv")

# ============ EMBEDDING MODEL (free, local) ============
# Using all-mpnet-base-v2: top-performing open-source model
# Comparable quality to OpenAI's text-embedding-ada-002
print("Loading embedding model...")
embedding_model = SentenceTransformer("all-mpnet-base-v2")

# ============ CLEANING (minimal + paper-consistent) ============
# Keep cleaning conservative; do NOT over-normalize away meaning.
JUNK_TITLES = {
    "anonymous", "none given to me", "none", "na", "n/a", "unknown", "",
    "i do not want to say", "do not want to say", "prefer not to say"
}
ABBREV_MAP = {
    "vp": "vice president",
    "svp": "senior vice president",
    "evp": "executive vice president",
    "ceo": "chief executive officer",
    "cfo": "chief financial officer",
    "coo": "chief operating officer",
    "cio": "chief information officer",
    "cto": "chief technology officer",
    "hr": "human resources",
    "it": "information technology",
    "ar": "accounts receivable",
    "a r": "accounts receivable",
    "ap": "accounts payable",
    "qa": "quality assurance",
    "qc": "quality control",
    "csr": "corporate social responsibility",
    "gm": "general manager",
    "rcm": "revenue cycle management",
    "esg": "environmental, social, and governance"
}
SENIORITY_TOKENS = {"sr","jr","senior","junior","i","ii","iii","iv"}

def clean_title(t):
    if t is None or (isinstance(t, float) and np.isnan(t)):
        return None
    t = str(t).strip().lower()
    if t == "" or t == "nan":
        return None

    # keep parenthetical content, remove parentheses
    t = re.sub(r"[()]", " ", t)

    # normalize abbreviations (word boundary)
    for k, v in ABBREV_MAP.items():
        t = re.sub(rf"\b{k}\b", v, t)

    t = t.replace("&", " and ")
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    # remove pure seniority markers (does not remove "manager/director")
    tokens = [w for w in t.split() if w not in SENIORITY_TOKENS]
    t = " ".join(tokens).strip()

    if t in JUNK_TITLES:
        return None
    return t

def normalize_soc_code(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    s = s.replace(".00", "").replace(".", "")
    s = re.sub(r"\s+", "", s)
    # normalize 151252 -> 15-1252
    m = re.match(r"^(\d{2})(\d{4})$", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    # normalize 15-1252 or 15-1252xx
    m = re.match(r"^(\d{2})-?(\d{4})", s)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return s

# ============ EMBEDDING HELPERS ============
def embed_texts(texts):
    """
    Returns np.array shape (n, d) using local sentence-transformers model.
    """
    return embedding_model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

def cosine_sim_matrix(A, B):
    # A: (n,d), B: (m,d)
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    B = B / np.linalg.norm(B, axis=1, keepdims=True)
    return A @ B.T

# ============ LOAD YOUR DATA ============
# all_reviews.csv already contains job_title + review columns
df = pd.read_csv(REVIEWS_PATH)
print(f"Loaded {len(df)} reviews")

# ============ LOAD O*NET SOC TITLES ============
# O*NET workbook: sheet "All Occupations" with header at row 2
onet = pd.read_excel(ONET_PATH, sheet_name="All Occupations", header=2)
onet = onet.rename(columns=lambda c: str(c).strip())

# Actual columns are: Code, Occupation (not O*NET-SOC Code, Title)
soc = onet[["Code", "Occupation"]].copy()
soc.columns = ["soc_code", "soc_title"]
soc["soc_code"] = soc["soc_code"].apply(normalize_soc_code)
soc["soc_title_clean"] = soc["soc_title"].apply(clean_title)
soc = soc.dropna(subset=["soc_code", "soc_title_clean"]).drop_duplicates(subset=["soc_code"]).reset_index(drop=True)

# ============ LOAD AIOE ============
aioe = pd.read_excel(AIOE_PATH)
aioe = aioe.rename(columns=lambda c: str(c).strip())

# Detect SOC column name flexibly
soc_col_candidates = [c for c in aioe.columns if "soc" in c.lower()]
if len(soc_col_candidates) == 0:
    raise ValueError("No SOC column detected in AIOE file.")
aioe_soc_col = soc_col_candidates[0]  # adjust if you prefer a specific one

aioe = aioe.rename(columns={aioe_soc_col: "soc_code"})
aioe["soc_code"] = aioe["soc_code"].apply(normalize_soc_code)
aioe = aioe.dropna(subset=["soc_code"]).drop_duplicates(subset=["soc_code"])

# ============ CLEAN + DEDUPE JOB TITLES ============
df["job_title_clean"] = df["job_title"].apply(clean_title)

unique_titles = (
    df.loc[df["job_title_clean"].notna(), "job_title_clean"]
      .drop_duplicates()
      .tolist()
)

# ============ EMBED JOB TITLES + SOC TITLES ============
print(f"Embedding {len(unique_titles)} unique job titles...")
job_vecs = embed_texts(unique_titles)
print(f"Embedding {len(soc)} SOC occupation titles...")
soc_vecs = embed_texts(soc["soc_title_clean"].tolist())

S = cosine_sim_matrix(job_vecs, soc_vecs)   # (n_titles, n_soc)

best_idx = np.argmax(S, axis=1)
best_sim = np.max(S, axis=1)

title_to_soc = pd.DataFrame({
    "job_title_clean": unique_titles,
    "soc_code": soc.loc[best_idx, "soc_code"].values,
    "soc_title": soc.loc[best_idx, "soc_title"].values,
    "cosine_similarity": best_sim
})

# ============ THRESHOLDING (drop non-informative titles) ============
# Paper: "By setting a classification threshold, we eliminate these instances."
# Practical approach: pick a fixed threshold (e.g., 0.55) or a data-driven one.

FIXED_THRESHOLD = 0.55  # Increased from 0.55 for stricter matching

title_to_soc["low_confidence"] = title_to_soc["cosine_similarity"] < FIXED_THRESHOLD
title_to_soc.loc[title_to_soc["low_confidence"], ["soc_code", "soc_title"]] = np.nan

# ============ MANUAL OVERRIDES FOR REIT INDUSTRY ============
# Pattern-based overrides: if job title CONTAINS the pattern, apply override
# Order matters: more specific patterns should come first
PATTERN_OVERRIDES = {
    #executive
    "executive": ("11-1011", "Chief Executives"),
    "exicutive": ("11-1011", "Chief Executives"),
    "president": ("11-1011", "Chief Executives"),
    "vice president": ("11-1011", "Chief Executives"),
    
    # AVP (Assistant Vice President) titles
    "avp": ("11-1011", "Chief Executives"  ),
    
    # Crew titles (REIT context = training/supervision)
    "crew supervisor": ("11-3131", "Training and Development Managers"),
    "crew trainer": ("11-3131", "Training and Development Managers"),
    "crew leader": ("11-3131", "Training and Development Managers"),
    "crew foreman": ("55-1019", "First-Line Supervisors of All Other Tactical Operations Specialists"),
    "crew member": ("55-1019", "First-Line Supervisors of All Other Tactical Operations Specialists"),
    "crew": ("11-3131", "Training and Development Managers"),  # fallback for other crew titles
    
    # Forklift/warehouse equipment
    "fork lift": ("53-7051", "Industrial Truck and Tractor Operators"),
    "forklift": ("53-7051", "Industrial Truck and Tractor Operators"),
    "turret operator": ("53-7051", "Industrial Truck and Tractor Operators"),
    
    # HVAC
    "hvac": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    
    #  Document 
    "imaging": ("43-4199", "Information and Record Clerks, All Other"),
    "production": ("25-4022", "Librarians and Media Collections Specialists"),

    # Bill and Account Collectors 
    "collection": ("43-3011", "Bill and Account Collectors"),
    "collector": ("43-3011", "Bill and Account Collectors"),
    
    # Asset/Infrastructure Integration Technicians (Telecom)
    "asset technician": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "asset integration technician": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    
    # Warehouse titles
    "warehouse supervisor": ("53-1047", "First-Line Supervisors of Transportation and Material-Moving Workers"),
    "warehouse lead": ("53-1047", "First-Line Supervisors of Transportation and Material-Moving Workers"),
    "warehouse manager": ("53-1047", "First-Line Supervisors of Transportation and Material-Moving Workers"),
    "warehouse forklift": ("53-7051", "Industrial Truck and Tractor Operators"),
    "forklift": ("53-7051", "Industrial Truck and Tractor Operators"),
    "warehouse worker": ("53-7062", "Laborers and Freight, Stock, and Material Movers, Hand"),
    "warehouse associate": ("53-7062", "Laborers and Freight, Stock, and Material Movers, Hand"),
    "warehouse administrator": ("43-5071", "Shipping, Receiving, and Inventory Clerks"),
    "warehouse operations": ("53-7062", "Laborers and Freight, Stock, and Material Movers, Hand"),
    "warehouse lead": ("53-1047", "First-Line Supervisors of Transportation and Material-Moving Workers"),
    
    
    # Accounts and Files
    "accounts receivable": ("43-4141", "New Accounts Clerks"),
    "accounts payable": ("43-4141", "New Accounts Clerks"),
    "payment process": ("43-4141", "New Accounts Clerks"),
    "biller": ("43-4071", "File Clerks"),
    "loan opener": ("43-4141", "New Accounts Clerks"),
    "loan processor": ("43-4141", "New Accounts Clerks"),
    "closing processor": ("43-4141", "New Accounts Clerks"),
    "closing clerk": ("43-4141", "New Accounts Clerks"),
    "closing assistant": ("43-4141", "New Accounts Clerks"),

    # Bookkeeping, Accounting, and Auditing Clerks
    "treasurer": ("43-3031", "Bookkeeping, Accounting, and Auditing Clerks"),
    
    
    #QC - Quality Control 
    "quality control": ("19-4099.01", "Quality Control Analysts"),
    "qc": ("19-4099.01", "Quality Control Analysts"),
    "qc technician": ("19-4099.01", "Quality Control Analysts"),

    # QA - Quality Assurance
    "qa": ("15-1253.00", "Software Quality Assurance Engineers and Technicians"),
    "quality assurance": ("15-1253.00", "Software Quality Assurance Engineers and Technicians"),

    # Medical Coders
    "medical coder": ("29-2072", "Medical Records Specialists"),
    "hcc coder": ("29-2072", "Medical Records Specialists"),
    "home health coder": ("29-2072", "Medical Records Specialists"),
    "remote inpatient coder": ("29-2072", "Medical Records Specialists"),
    "remote outpatient coder": ("29-2072", "Medical Records Specialists"),
    "oncology": ("29-2072", "Medical Records Specialists"),
    "cpc": ("29-2072", "Medical Records Specialists"),
    "ed coder": ("29-2072", "Medical Records Specialists"),
    "revenue cycle management": ("29-2072", "Medical Records Specialists"),


    # Process -> Customer Service
    "voice process": ("43-4051.00", "Customer Service Representatives"),
    "process voice": ("43-4051.00", "Customer Service Representatives"),
    "telecaller": ("43-4051.00", "Customer Service Representatives"),  
    "process trainer": ("43-4051.00", "Customer Service Representatives"),
    "process coach": ("43-4051.00", "Customer Service Representatives"),
    "process supervisor": ("43-4051.00", "Customer Service Representatives"),
    "process analyst": ("43-4051.00", "Customer Service Representatives"),
    "csr": ("43-4051.00", "Customer Service Representatives"),

    # 11-9151,Social and Community Service Managers
    # Corporate Social Responsibility
    "corporate social responsibility": ("11-9151", "Social and Community Service Managers"),

    # Financial Risk Specialist
    "risk": ("13-2054", "Financial Risk Specialists"),

    # Human Resources
    "talent": ("13-1071", "Human Resources Specialist"),
    "hrbp": ("13-1071", "Human Resources Specialists"),
    "hrb": ("13-1071", "Human Resources Specialists"),

    # Auditors
    "auditor": ("13-2011", "Accountants and Auditors"),
    "audit": ("13-2011", "Accountants and Auditors"),


    # Environemntal Compliance Inspectors
    "sustainability": ("13-1041.01", "Environmental Compliance Inspectors"),

    # Financial and Investment Analysts
    "portfolio retention": ("13-2051", "Financial and Investment Analysts"), 

    #Data Entry
    "data entry": ("43-9021", "Data Entry Keyers"),


    # Asset Management in terms of Property
    "asset manage": ("11-9141", "Property, Real Estate, and Community Association Managers"),
    "asset spec": ("11-9141", "Property, Real Estate, and Community Association Managers"),

    # FIELD OPERATIONS and TECHNICIAN

    # Field/Operations Technicians (Infrastructure/Telecom/Data Center)
    "field technician": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "field tech": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "field service tech": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "field maintenance tech": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "field operations tech": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "field operation tech": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "operations technician": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "operation technician": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "ibx": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"), # Equinix IBX
    "field engineer": ("17-2199", "Engineers, All Other"), # Often glorified tech title, but Engineer works
    "field service engineer": ("17-2199", "Engineers, All Other"),
    
    # Operations Support/Specialists (often mapped to Airfield by mistake)
    "operation specialist": ("13-1199", "Business Operations Specialists, All Other"),
    "operations specialist": ("13-1199", "Business Operations Specialists, All Other"),
    "operation support": ("13-1199", "Business Operations Specialists, All Other"),
    "operations support": ("13-1199", "Business Operations Specialists, All Other"),
    "sector specialist": ("13-1199", "Business Operations Specialists, All Other"),

    # Field Supervisors (Technical)
    "field supervisor": ("49-1011", "First-Line Supervisors of Mechanics, Installers, and Repairers"),
    "field superintendent": ("49-1011", "First-Line Supervisors of Mechanics, Installers, and Repairers"),
    
    # Field/Operations Managers
    "field operations manager": ("11-1021", "General and Operations Managers"),
    "field operation manager": ("11-1021", "General and Operations Managers"),
    "field manager": ("11-1021", "General and Operations Managers"),
    "manager field operations": ("11-1021", "General and Operations Managers"),

    # Specific Non-Technical Field Roles
    "field trainer": ("13-1151", "Training and Development Specialists"),
    "field recruiter": ("13-1071", "Human Resources Specialists"),

    # All Driver Jobs
    
    # Heavy/Commercial Truck Drivers (CDL Class A/B, Large Trucks)
    "class a cdl": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),
    "class a truck": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),
    "class a commercial": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),
    "cdl a": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),
    "class b cdl": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),
    "class b driver": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),
    "cdl b": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),
    "dz truck": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),  # Canadian license
    "dz driver": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),
    "hgv driver": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),  # Heavy Goods Vehicle
    "log truck": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),
    "fuel truck": ("53-3032", "Heavy and Tractor-Trailer Truck Drivers"),

    # Light Truck/Delivery Drivers
    "delivery driver": ("53-3033", "Light Truck Drivers"),
    "route driver": ("53-3033", "Light Truck Drivers"),
    "logistics driver": ("53-3033", "Light Truck Drivers"),
    "courier driver": ("53-3033", "Light Truck Drivers"),
    "courrier driver": ("53-3033", "Light Truck Drivers"),  # typo
    "shred driver": ("53-3033", "Light Truck Drivers"),
    "shred tech driver": ("53-3033", "Light Truck Drivers"),
    "secure shred": ("53-3033", "Light Truck Drivers"),
    "records management driver": ("53-3033", "Light Truck Drivers"),
    "van driver": ("53-3033", "Light Truck Drivers"),
    "non cdl driver": ("53-3033", "Light Truck Drivers"),
    "local truck": ("53-3033", "Light Truck Drivers"),

    # Shuttle/Chauffeur
    "shuttle driver": ("53-3053", "Shuttle Drivers and Chauffeurs"),

    # Forklift/Industrial Equipment Operators  
    "reach truck": ("53-7051", "Industrial Truck and Tractor Operators"),
    "high reach": ("53-7051", "Industrial Truck and Tractor Operators"),
    "lift truck operator": ("53-7051", "Industrial Truck and Tractor Operators"),
    "fork truck": ("53-7051", "Industrial Truck and Tractor Operators"),

    # Driver Supervisors
    "lead driver": ("53-1047", "First-Line Supervisors of Transportation and Material-Moving Workers"),
    "first seat driver": ("53-1047", "First-Line Supervisors of Transportation and Material-Moving Workers"),

    # Helper/Support
    "driver helper": ("53-7062", "Laborers and Freight, Stock, and Material Movers, Hand"),

}

# Exact match overrides: job title must EQUAL the key exactly
EXACT_OVERRIDES = {
    
    # Accounts Receivable titles
    "ar executive": ("43-4141", "New Accounts Clerks"),
    "a r specialist": ("43-4141", "New Accounts Clerks"),
    "ar analyst": ("43-4141", "New Accounts Clerks"),
    "medical ar": ("43-4141", "New Accounts Clerks"),
    "arccounts receivable": ("43-4141", "New Accounts Clerks"),
    
    # Training titles
    "trainer": ("11-3131", "Training and Development Managers"),
    "peer trainer": ("11-3131", "Training and Development Managers"),
    "elearning specialist": ("11-3131", "Training and Development Managers"),
    
    # Coordinator
    "coordinator": ("55-1019", "First-Line Supervisors of All Other Tactical Operations Specialists"),
    
    # Accounting
    "staff accountant": ("43-3031", "Bookkeeping, Accounting, and Auditing Clerks"),
    "staff accoutant": ("43-3031", "Bookkeeping, Accounting, and Auditing Clerks"),  # typo version
    
    # Executive/management
    "vice president asset management": ("11-1011", "Chief Executives"),
    "director": ("11-1011", "Chief Executives"),
    "director ux": ("11-1011", "Chief Executives"),
    "assistance store manager": ("11-3013", "Facilities Managers"),

    # Field/technician titles
    "field technician": ("55-1019", "First-Line Supervisors of All Other Tactical Operations Specialists"),
    "tower technician": ("53-7021", "Crane and Tower Operators"),
    "scn field operations technician": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),

    # Product/marketing
    "product specialist": ("11-2021", "Marketing Managers"),
    "prosuct specialist": ("11-2021", "Marketing Managers"),  # typo version
    "bus dev": ("11-2021", "Marketing Managers"),

    # Insurance/underwriting
    "talent underwriter": ("13-2053", "Insurance Underwriters"),
    "documentation specialist": ("13-2053", "Insurance Underwriters"),

    # Software/architect titles
    "principal software architect": ("15-1252", "Software Developers"),
    "principal architect": ("17-1011", "Architects, Except Landscape and Naval"),
    "cnd specialist": ("15-1252", "Software Developers"),
    "certified coding specialist": ("15-1252", "Software Developers"),

    # Engineering titles
    "principal engineer": ("17-2199", "Engineers, All Other"),
    "lead engineer": ("17-2199", "Engineers, All Other"),
    "critical facility engineer": ("17-2199", "Engineers, All Other"),
    "technical support engineer": ("17-2199", "Engineers, All Other"),
    "critical infrastructure engineer": ("17-2199", "Engineers, All Other"),
    "technical consultant": ("17-2199", "Engineers, All Other"),
    "turn technician": ("17-2199", "Engineers, All Other"),
    "tech lead": ("17-2199", "Engineers, All Other"),
    "technical lead": ("17-2199", "Engineers, All Other"),
    "graduate engineer trainee": ("17-2199", "Engineers, All Other"),

    # HR titles
    "ta specialist": ("13-1071", "Human Resources Specialists"),
    "onboarding specialist": ("13-1071", "Human Resources Specialists"),
    "manager talent acquisition": ("13-1071", "Human Resources Specialists"),
    "manager hrbp": ("13-1071", "Human Resources Specialists"), # hr business partner
    "hrbp": ("13-1071", "Human Resources Specialists"),
    "hrb": ("13-1071", "Human Resources Specialists"),
    "hrb partner": ("13-1071", "Human Resources Specialists"),

    # Operations/command
    "hosting operations associate": ("55-1015", "Command and Control Center Officers"),

    # Data/technician titles
    "data analyst": ("15-2051.00", "Data Scientists"),
    "member of the technical staff": ("17-2199", "Engineers, All Other"),
    "associate data center technician": ("15-1243", "Data Warehousing Specialists"),
    "digital technician": ("15-1243", "Data Warehousing Specialists"),
    "dc ops technician": ("15-1243", "Data Warehousing Specialists"),
    "ml engineer": ("15-1243", "Data Warehousing Specialists"),
    "asset management technician": ("15-1243", "Data Warehousing Specialists"),
    "digital imaging specialist": ("15-1243", "Data Warehousing Specialists"),
    "data imaging specialist": ("15-1243.01", "Data Warehousing Specialists"),
    "technician tier": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "technician 1": ("17-3023", "Electrical and Electronic Engineering Technologists and Technicians"),
    "remote medical coder": ("29-2072", "Medical Records Specialists"),
    "information technology asset management coordinator": ("15-1299", "Computer Occupations, All Other"),
    
    # QA titles
    "qa technician": ("15-1253.00", "Software Quality Assurance Engineers and Technicians"),
    "qa engineer": ("15-1253.00", "Software Quality Assurance Engineers and Technicians"),
    "qa analyst": ("15-1253.00", "Software Quality Assurance Engineers and Technicians"),
    "qa manager": ("15-1253.00", "Software Quality Assurance Engineers and Technicians"),
    "qa lead": ("15-1253.00", "Software Quality Assurance Engineers and Technicians"),
    "qa specialist": ("15-1253.00", "Software Quality Assurance Engineers and Technicians"),
    
    # Information and Record Clerks
    "application support analyst": ("43-4199", "Information and Record Clerks, All Other"),
    "outsourced records specialist": ("43-4199", "Information and Record Clerks, All Other"),
    "record centre specialist": ("43-4199", "Information and Record Clerks, All Other"),
    "imaging production supervisor": ("43-4199", "Information and Record Clerks, All Other"),


    "research and correspondence specialist": ("43-4021", "Correspondence Clerks"),
    "research and correspondence assistant": ("43-4021", "Correspondence Clerks"),
    
    # Warehouse/shipping
    "plant associate": ("43-5111", "Weighers, Measurers, Checkers, and Samplers, Recordkeeping"),
    "shipper receiver": ("43-5071", "Shipping, Receiving, and Inventory Clerks"),
    "direct warehouse operator": ("43-5111", "Weighers, Measurers, Checkers, and Samplers, Recordkeeping"),
    
    # Team Leads
    "team lead": ("51-2091", "Team Assemblers"),


    # Process -> Customer Service
    "process": ("43-4051.00", "Customer Service Representatives"),

    # Leasing - Real Estate Brokers
    "lease account": ("41-9021", "Real Estate Brokers"),
    "lease analyst": ("41-9021", "Real Estate Brokers"),
    "lease admin": ("41-9021", "Real Estate Brokers"),
    "lease special": ("41-9021", "Real Estate Brokers"),
    "lease consult": ("41-9021", "Real Estate Brokers"),
    "leasing associate": ("41-9021", "Real Estate Brokers"),
    "leasing counsel": ("41-9021", "Real Estate Brokers"),
    "leasing counselor": ("41-9021", "Real Estate Brokers"),
    "leasing director": ("41-9021", "Real Estate Brokers"),
    "accounts leasing": ("41-9021", "Real Estate Brokers"),
    "national accounts leasing": ("41-9021", "Real Estate Brokers"),


    # Financial Managers
    "manager financial reporting": ("11-3031.00", "Financial Managers"),




    

    
}

# Apply overrides
override_count = 0

for idx, row in title_to_soc.iterrows():
    title = row["job_title_clean"]
    if pd.isna(title):
        continue
    
    # Check exact overrides first (higher priority)
    if title in EXACT_OVERRIDES:
        soc_code, soc_title = EXACT_OVERRIDES[title]
        title_to_soc.at[idx, "soc_code"] = soc_code
        title_to_soc.at[idx, "soc_title"] = soc_title
        title_to_soc.at[idx, "low_confidence"] = False
        override_count += 1
        continue
    
    # Check pattern overrides (apply first matching pattern)
    for pattern, (soc_code, soc_title) in PATTERN_OVERRIDES.items():
        if pattern in title:
            title_to_soc.at[idx, "soc_code"] = soc_code
            title_to_soc.at[idx, "soc_title"] = soc_title
            title_to_soc.at[idx, "low_confidence"] = False
            override_count += 1
            break

print(f"Applied {override_count} manual overrides")

# ============ MERGE BACK TO REVIEWS + MERGE AIOE ============
df_out = df.merge(title_to_soc, on="job_title_clean", how="left")
df_out = df_out.merge(aioe, on="soc_code", how="left")

# ============ SAVE ============
df_out.to_csv(OUT_REVIEWS, index=False)
title_to_soc.to_csv(OUT_MAPPING, index=False)

print("Saved outputs:")
print(" -", OUT_REVIEWS)
print(" -", OUT_MAPPING)
print("\nCoverage:")
print(" - share with SOC assigned:", df_out["soc_code"].notna().mean())