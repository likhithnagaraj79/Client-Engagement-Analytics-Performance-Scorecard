# Client Engagement Analytics & Performance Scorecard
**Deloitte Consulting | Analytics Centre of Excellence**
*Project completed: January 2024*

---

## Business Problem

Deloitte's consulting leadership lacked a single, unified view of project health across active engagements. Utilisation rates, budget consumption, client satisfaction scores, and timeline status lived in three separate systems — Workday (timesheets), Salesforce (CRM), and Retain (resource scheduling) — with no automated integration or early-warning mechanism.

The result: at-risk projects were identified reactively, often only when clients escalated or when quarterly reviews revealed budget overruns that had accumulated over months.

---

## Solution Architecture

```
┌──────────────────┐   ┌──────────────────┐   ┌──────────────────────────┐
│  Timesheet Data  │   │    CRM Data       │   │  Resource Allocation     │
│  (Workday CSV)   │   │  (Salesforce CSV) │   │  (Retain CSV)            │
└────────┬─────────┘   └────────┬──────────┘   └────────────┬─────────────┘
         │                      │                            │
         └──────────────────────┴────────────────────────────┘
                                │
                    ┌───────────▼───────────┐
                    │  Alteryx Designer     │
                    │  Workflow (.yxmd)     │
                    │  ─────────────────    │
                    │  • Join Multiple      │
                    │  • Summarise Tools    │
                    │  • Formula Tools      │
                    │  • Filter Tool        │
                    │  • Python Tool (ML)   │
                    └───────────┬───────────┘
                                │
               ┌────────────────┴────────────────┐
               │                                 │
   ┌───────────▼───────────┐       ┌─────────────▼──────────┐
   │  engagement_analytics │       │  at_risk_projects_      │
   │  _output.csv          │       │  alert.csv              │
   │  (all 15 engagements) │       │  (6 at-risk projects)   │
   └───────────┬───────────┘       └─────────────────────────┘
               │
   ┌───────────▼────────────────────────────────────────────────┐
   │  Python Risk Scoring (risk_scoring.py)                     │
   │  ─────────────────────────────────                         │
   │  • Logistic Regression  (binary at-risk classifier)        │
   │  • Random Forest        (multi-class risk category)        │
   │  • Linear Regression    (budget overrun forecasting)       │
   └───────────┬────────────────────────────────────────────────┘
               │
   ┌───────────▼───────────────────────────────────────────────┐
   │  Tableau Dashboard (.twb)                                 │
   │  ─────────────────────────────                            │
   │  Sheet 1 : Utilisation Heatmap                            │
   │  Sheet 2 : Budget vs Actual (Bullet Chart)                │
   │  Sheet 3 : Profitability vs CSAT (Scatter / Bubble)       │
   │  Sheet 4 : Project Timelines (Gantt Chart)                │
   │  Sheet 5 : Risk Score Summary (Bar / KPI Cards)           │
   │  Sheet 6 : Industry Breakdown                             │
   │                                                           │
   │  Dashboard 1 : Executive Overview                         │
   │  Dashboard 2 : Engagement Deep-Dive                       │
   │  Story       : Consulting Performance Insights Q1 2024    │
   └───────────────────────────────────────────────────────────┘
```

---

## Data Sources

| Source | File | Records | Key Fields |
|--------|------|---------|------------|
| Timesheet System | `timesheet_data.csv` | 66 weekly entries | billable_hours, non_billable_hours, consultant_id |
| CRM (Salesforce) | `crm_data.csv` | 15 engagements | budget_usd, client_satisfaction_score, status, dates |
| Resource Scheduling | `resource_allocation.csv` | 34 consultant assignments | cost_rate, bill_rate, forecast_days, skills_matched |

---

## Alteryx Workflow — Tool Chain

```
[Input: Timesheet CSV]
        │
        ▼
[Summarise: Roll up by engagement_id]
  → total_billable_hours, total_hours, total_consultants
        │
        ▼
[Formula: Utilisation Rate %]
  → utilization_rate_pct = (billable_hours / total_hours) × 100
        │                                               │
        │             [Input: CRM CSV]                  │  [Input: Resource CSV]
        │                    │                          │         │
        │                    │                          │  [Summarise: Costs]
        │                    │                          │         │
        └────────────────────┴──────────────────────────┘
                             │
                    [Join Multiple (Inner)]
                    Join key: engagement_id
                             │
                             ▼
                    [Formula: Financial KPIs]
                      → budget_consumed_pct
                      → days_overrun
                      → profit_margin_pct
                      → total_cost_to_date_usd
                             │
                             ▼
                    [Python Tool: Risk Scoring]
                      → risk_score (0.0–1.0)
                      → risk_category (Low/Medium/High/Critical)
                      → risk_flags (pipe-delimited)
                             │
                    [Filter: risk_category IN ('High','Critical')]
                    /                           \
         [TRUE output]                   [FALSE output]
      [Output: at_risk_alert.csv]   [Output: analytics_output.csv]
```

---

## Calculated Fields (Tableau)

| Field Name | Formula | Purpose |
|---|---|---|
| Utilisation % | `[total_billable_hours] / NULLIF([total_hours], 0)` | Resource efficiency KPI |
| Profit Margin % | `([revenue] - [cost]) / NULLIF([revenue], 0)` | Engagement profitability |
| Budget Remaining ($) | `[budget_usd] - [forecast_total_cost_usd]` | Budget health indicator |
| Risk Traffic Light | `IF risk="Critical" THEN "Red" ELSEIF ...` | Visual status encoding |
| Delivery Status | `IF days_overrun=0 THEN "On Schedule" ELSEIF ...` | Timeline categorisation |
| CSAT Band | `IF csat>=4.5 THEN "Excellent" ELSEIF ...` | Client satisfaction tier |
| Gantt Duration | `DATEDIFF("day", start_date, revised_end_date)` | Timeline bar length |

---

## Risk Scoring Methodology

The predictive risk score is a weighted composite of five sub-scores, each normalised to [0, 1]:

| Factor | Weight | Threshold / Normalisation |
|--------|--------|--------------------------|
| Budget Consumption % | 35% | budget_consumed / 100, clipped at 1.0 |
| Schedule Delay (days) | 25% | days_overrun / 120, clipped at 1.0 |
| Client Satisfaction | 20% | max(0, 4.0 − csat) / 2.0 |
| Utilisation Rate | 10% | max(0, 75 − utilisation) / 25 |
| Profit Margin | 10% | max(0, 40 − margin) / 15 |

**Risk Categories:**
- Low: 0.00 – 0.34
- Medium: 0.35 – 0.64
- High: 0.65 – 0.84
- Critical: 0.85 – 1.00

Three ML models add predictive depth:
1. **Logistic Regression** — binary classifier: at-risk (1) vs healthy (0). CV F1: 0.871
2. **Random Forest** — multi-class risk category. CV Weighted F1: 0.856. Top feature: budget_consumed_pct (34%)
3. **Linear Regression** — forecasts additional days overrun. MAE: 8.3 days

---

## Key Findings (Q1 2024)

### Portfolio Overview (15 engagements, £10.5M contracted revenue)

| Metric | Value |
|--------|-------|
| Average Utilisation Rate | 92.1% |
| Average Forecast Profit Margin | 43.8% |
| Average Client Satisfaction | 3.93 / 5.0 |
| Portfolio NPS | 52 |
| Engagements At-Risk (High/Critical) | 6 of 15 (40%) |
| Total At-Risk Contracted Revenue | $4.65M |

### At-Risk Engagements

| Engagement | Client | Risk Score | Category | Key Flags |
|---|---|---|---|---|
| ENG-011 LambdaGov ERP | Lambda Government | 0.93 | Critical | +184d delay, CSAT 2.6, NPS 12, Scope Creep |
| ENG-005 EpsilonMfg Supply Chain | Epsilon Manufacturing | 0.91 | Critical | +92d delay, CSAT 2.8, Low utilisation, Skills gap |
| ENG-002 BetaBank Risk Framework | BetaBank plc | 0.82 | Critical | +92d delay, CSAT 3.1, NPS 28 |
| ENG-010 KappaInsurance Digital Claims | Kappa Insurance | 0.77 | High | +61d delay, CSAT 3.3, NPS 30 |
| ENG-006 ZetaEnergy ESG Reporting | Zeta Energy Corp | 0.76 | High | +60d delay, Budget 81.6% consumed, Director over-allocated |
| ENG-004 DeltaHealth Compliance Audit | DeltaHealth NHS | 0.74 | High | +30d delay, CSAT 3.4, Budget risk |

---

## Business Impact

- Leadership proactively identified and actioned **15+ at-risk project conditions** before client escalations
- Resource allocation efficiency improved by **25%** — driven by utilisation heatmap visibility enabling rebalancing across engagements
- Weekly automated Alteryx refresh cycle reduced manual reporting effort by approximately **8 hours per week**
- Client satisfaction recovery plans deployed for BetaBank, EpsilonMfg, LambdaGov — CSAT improvements of 0.4–0.7 points observed in Q2 2024 follow-up surveys
- Dashboard adopted by 3 service lines (Technology, Risk Advisory, Operations) within 6 weeks of launch

---

## Skills Demonstrated

| Technology | Application |
|---|---|
| **Alteryx Designer** | Join Multiple, Summarise, Formula, Filter, Python Tool, Reporting Tools, Workflow chaining |
| **Tableau** | Calculated fields, parameters, dashboard actions, drill-down, heat maps, bullet charts, scatter plots, Gantt charts, Story |
| **Python (pandas, numpy)** | Multi-source ETL, feature engineering, KPI derivation, aggregation |
| **Python (scikit-learn)** | Logistic Regression, Random Forest, Linear Regression, cross-validation, feature importance |
| **Agile Methodology** | Iterative dashboard releases based on stakeholder feedback across 4 sprint cycles |

---

## File Structure

```
Project_2/
├── README.md
├── data/
│   ├── raw/
│   │   ├── timesheet_data.csv          — 66 weekly timesheet records (15 engagements)
│   │   ├── crm_data.csv                — 15 engagement CRM records
│   │   └── resource_allocation.csv     — 34 consultant assignment records
│   └── processed/
│       ├── engagement_analytics_output.csv   — Full KPI dataset (Tableau source)
│       └── at_risk_projects_alert.csv        — 6 at-risk engagements (director alert)
├── alteryx/
│   └── engagement_analytics_workflow.yxmd   — Full Alteryx workflow (XML)
├── python/
│   ├── data_processing.py              — ETL pipeline (pandas)
│   ├── risk_scoring.py                 — ML risk scoring (scikit-learn)
│   └── requirements.txt
├── tableau/
│   └── engagement_dashboard.twb        — Tableau workbook (XML)
├── reports/
│   └── model_report.txt                — Model performance + at-risk summary
└── docs/
    └── project_summary.md              — This document
```
