"""Curated multi-class enterprise document corpus for training & evaluation.

Categories (7):
- Human Resources
- Finance
- Legal
- Information Technology
- Operations
- Compliance
- General Documentation
"""

from __future__ import annotations

SAMPLE_DOCUMENTS: list[tuple[str, str]] = [
    # Human Resources (12)
    ("Employees are eligible for 20 days of annual paid leave and 10 days of sick leave per calendar year.", "Human Resources"),
    ("New hire onboarding includes orientation, benefits enrollment, payroll registration, and manager introduction.", "Human Resources"),
    ("Annual performance appraisals evaluate employee goals, leadership competencies, and career development plans.", "Human Resources"),
    ("Parental leave policy grants sixteen weeks of paid maternity leave and four weeks of paternity leave.", "Human Resources"),
    ("Recruitment teams must conduct structured interviews and document candidate feedback before extending job offers.", "Human Resources"),
    ("Remote work guidelines allow eligible employees to work from home two days per week with supervisor approval.", "Human Resources"),
    ("Termination procedures require exit interviews, return of company badges, and final paycheck processing.", "Human Resources"),
    ("Employee training stipends reimburse up to $1500 annually for approved workshops and professional certifications.", "Human Resources"),
    ("Code of conduct prohibits workplace harassment, discrimination, and retaliation against reporting staff.", "Human Resources"),
    ("Salary bands and promotion criteria are reviewed annually by compensation specialists and department heads.", "Human Resources"),
    ("Attendance tracking records employee working hours, overtime approvals, and shift schedules.", "Human Resources"),
    ("Health insurance coverage extends to full-time employees and eligible dependents starting on day one.", "Human Resources"),

    # Finance (12)
    ("Quarterly financial statements include balance sheets, income statements, and cash flow forecasts for board review.", "Finance"),
    ("Expense reimbursement claims require itemized receipts submitted within thirty days of business travel.", "Finance"),
    ("Annual budget allocation plans estimate department operating expenses, capital expenditure, and revenue targets.", "Finance"),
    ("Accounts payable verifies vendor invoices against approved purchase orders prior to releasing bank payments.", "Finance"),
    ("Revenue recognition follows accrual accounting principles and is reconciled monthly against billing ledgers.", "Finance"),
    ("Corporate credit card holders must submit monthly reconciliation reports to the treasury team.", "Finance"),
    ("Tax filing schedules mandate timely submission of corporate income tax, GST, and payroll withholding returns.", "Finance"),
    ("Capital investment proposals over $50,000 require return on investment analysis and CFO approval.", "Finance"),
    ("Fixed asset depreciation schedules are calculated using the straight-line method over useful asset life.", "Finance"),
    ("Cost center variance reports compare actual monthly spending against approved quarterly budgets.", "Finance"),
    ("Payroll disbursement transfers net salaries, bonuses, and tax deductions on the last working day.", "Finance"),
    ("External auditors review ledger balances, bank reconciliations, and internal financial controls annually.", "Finance"),

    # Legal (12)
    ("Non-disclosure agreements protect confidential trade secrets and proprietary business information shared between parties.", "Legal"),
    ("Service level contracts specify liability limits, indemnification clauses, dispute resolution, and governing law.", "Legal"),
    ("Intellectual property ownership of software developed during employment vests exclusively in the company.", "Legal"),
    ("Contract termination requires sixty days written notice and fulfillment of all outstanding obligations.", "Legal"),
    ("License agreements grant non-exclusive usage rights subject to geographic and seat-count restrictions.", "Legal"),
    ("Force majeure clauses excuse delayed performance caused by unforeseen disasters beyond reasonable control.", "Legal"),
    ("Legal counsel must review all vendor master service agreements before executive signature.", "Legal"),
    ("Arbitration provisions require commercial disputes to be settled before entering civil litigation.", "Legal"),
    ("Employment contracts define confidentiality duties, notice periods, and non-solicitation covenants.", "Legal"),
    ("Warranty disclaimers limit implied warranties to the maximum extent permitted by applicable statute.", "Legal"),
    ("Subpoena response protocols instruct staff to preserve relevant documents and notify legal immediately.", "Legal"),
    ("Partnership deeds outline equity splits, voting rights, capital contributions, and dissolution terms.", "Legal"),

    # Information Technology (12)
    ("All production servers must enforce multi-factor authentication, SSH key access, and automated security patching.", "Information Technology"),
    ("Database backups run daily at midnight with encrypted snapshots retained for thirty days in cold storage.", "Information Technology"),
    ("Password policy requires twelve-character passphrases rotated periodically and stored in a password manager.", "Information Technology"),
    ("Incident response runbooks cover outage triage, root cause analysis, firewall isolation, and recovery testing.", "Information Technology"),
    ("Cloud infrastructure provisioning uses automated scripts, network segmentation, and least-privilege IAM roles.", "Information Technology"),
    ("Software deployment pipelines execute unit tests, static code analysis, and staging smoke checks before release.", "Information Technology"),
    ("Endpoint laptops must enable full-disk encryption, antivirus protection, and automatic screen locking.", "Information Technology"),
    ("API gateway configurations enforce rate limiting, TLS encryption, request validation, and latency monitoring.", "Information Technology"),
    ("VPN connectivity is mandatory when accessing internal git repositories, staging databases, or admin dashboards.", "Information Technology"),
    ("Disaster recovery drills validate failover switching, replication lag, and recovery time objectives quarterly.", "Information Technology"),
    ("Source code version control requires pull request reviews, branch protection rules, and commit traceability.", "Information Technology"),
    ("Network intrusion detection monitors suspicious traffic anomalies, port scans, and unauthorized login attempts.", "Information Technology"),

    # Operations (12)
    ("Warehouse inventory counts are conducted weekly to reconcile physical stock with supply chain forecasts.", "Operations"),
    ("Standard operating procedures define packaging quality checks, shipping labels, and carrier dispatch schedules.", "Operations"),
    ("Facility maintenance plans schedule preventive HVAC inspections, elevator servicing, and safety drills.", "Operations"),
    ("Procurement workflows evaluate supplier lead times, unit pricing, minimum order quantities, and reliability.", "Operations"),
    ("Fleet logistics optimize delivery routes to reduce fuel consumption, transit delays, and vehicle downtime.", "Operations"),
    ("Customer support operations track ticket resolution times, escalation paths, and shift handover notes.", "Operations"),
    ("Manufacturing assembly lines monitor defect rates, machine uptime, and raw material replenishment triggers.", "Operations"),
    ("Vendor onboarding checklists verify warehouse capacity, delivery insurance, and quality certifications.", "Operations"),
    ("Business continuity plans assign alternate offices, backup suppliers, and emergency communication rosters.", "Operations"),
    ("Office supplies inventory is replenished automatically whenever stock falls below reorder thresholds.", "Operations"),
    ("Quality assurance inspections test batch samples before approving finished goods for retail distribution.", "Operations"),
    ("Logistics SLA dashboards track on-time delivery percentage, damaged freight claims, and turnaround times.", "Operations"),

    # Compliance (12)
    ("Data retention regulations mandate storing customer consent records for seven years and purging expired data.", "Compliance"),
    ("Internal compliance audits verify adherence to ISO 27001 controls, GDPR privacy rules, and industry mandates.", "Compliance"),
    ("Whistleblower protection policy allows anonymous reporting of fraud, bribery, or regulatory violations.", "Compliance"),
    ("Anti-money laundering screening checks customer identities against global sanctions and watchlists.", "Compliance"),
    ("Risk management registers document likelihood scores, mitigation owners, and quarterly control assessments.", "Compliance"),
    ("Privacy impact assessments are mandatory before launching systems that process sensitive personal data.", "Compliance"),
    ("Regulatory breach notification procedures require alerting supervisory authorities within seventy-two hours.", "Compliance"),
    ("Conflict of interest disclosures must be submitted annually by executives, board members, and buyers.", "Compliance"),
    ("Record keeping standards ensure immutable audit logs, version histories, and documented policy approvals.", "Compliance"),
    ("Gift and hospitality limits prohibit accepting vendor gifts exceeding $100 without compliance approval.", "Compliance"),
    ("Third-party vendor due diligence assesses cybersecurity posture, data handling, and regulatory standing.", "Compliance"),
    ("Periodic ethics training certifies that every employee understands bribery prevention and fair dealing rules.", "Compliance"),

    # General Documentation (12)
    ("Welcome handbook provides an overview of company history, mission statement, values, and office directory.", "General Documentation"),
    ("Meeting minutes summarize discussion topics, action items, owners, and target completion dates.", "General Documentation"),
    ("Project charter defines project scope, objectives, stakeholder list, timeline milestones, and deliverables.", "General Documentation"),
    ("Newsletter bulletin highlights quarterly achievements, community events, announcements, and new office hours.", "General Documentation"),
    ("User guide explains step by step how to navigate dashboards, export reports, and configure notification preferences.", "General Documentation"),
    ("Frequently asked questions answer common inquiries about parking passes, cafeteria timings, and visitor badges.", "General Documentation"),
    ("Template library offers standardized slide decks, memo layouts, and executive summary formats.", "General Documentation"),
    ("Glossary of organizational terms defines common acronyms, department names, and internal abbreviations.", "General Documentation"),
    ("Annual retrospective compiles lessons learned, cross-team feedback, and planning goals for next year.", "General Documentation"),
    ("Conference travel brief lists venue addresses, session agendas, speaker notes, and hotel check-in details.", "General Documentation"),
    ("Internal wiki index organizes reference guides, team charters, and contact directories by topic.", "General Documentation"),
    ("Release overview notes highlight general usability improvements, updated documentation, and support channels.", "General Documentation"),
]

CATEGORIES = sorted({label for _, label in SAMPLE_DOCUMENTS})
