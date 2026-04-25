# Client Engagement Analytics & Performance Scorecard

**Organisation:** Deloitte Consulting — Analytics Centre of Excellence
**Role:** Data Analytics Consultant
**Period:** October 2023 – January 2024

---

## Overview

A unified analytics platform that integrates project data from three systems — timesheets, CRM, and resource scheduling — to give leadership real-time visibility into engagement health, resource utilisation, and at-risk project identification.

**Impact:**
- Proactively addressed 15+ at-risk project conditions before client escalation
- Improved resource allocation efficiency by 25%
- Reduced weekly reporting effort by ~8 hours through Alteryx automation

---

## Technology Stack

| Component | Technology |
|---|---|
| ETL / Workflow Automation | Alteryx Designer |
| Data Visualisation | Tableau Desktop / Public |
| Predictive Analytics | Python (scikit-learn) |
| Data Processing | Python (pandas, numpy) |
| Data Sources | CSV (simulating Workday, Salesforce, Retain) |

---

## Quick Start

### 1. Run the ETL pipeline (Python)
```bash
cd python
pip install -r requirements.txt
python data_processing.py
python risk_scoring.py
```

### 2. Open the Alteryx Workflow
Open `alteryx/engagement_analytics_workflow.yxmd` in Alteryx Designer and run.

### 3. Open the Tableau Dashboard
Open `tableau/engagement_dashboard.twb` in Tableau Desktop or Tableau Public.
Connect to `data/processed/engagement_analytics_output.csv` when prompted.

---

## Project Structure

```
Project_2/
├── data/raw/           — Raw CSVs: timesheet, CRM, resource allocation
├── data/processed/     — Alteryx/Python output CSVs for Tableau
├── alteryx/            — Alteryx workflow (.yxmd)
├── python/             — ETL and ML scripts
├── tableau/            — Tableau workbook (.twb)
├── reports/            — Model performance report
└── docs/               — Full project documentation
```

See `docs/project_summary.md` for full architecture, methodology, and findings.
