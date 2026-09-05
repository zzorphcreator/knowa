#!/usr/bin/env python3
"""Generate the fixed corpus for the vector-vs-graph ablation.

Writes 24 short markdown documents about a fictional company (Meridian Labs) into
--out (default ./ablation_corpus). The corpus is not arbitrary — fact placement is
the experiment:

  * Every target fact is a pair of spaCy-recognisable named entities (PERSON, ORG,
    GPE, DATE, PRODUCT). Generic noun phrases like "the billing service" are not
    extracted as entities by en_core_web_sm and would never enter the graph.

  * Category-A facts are deliberately buried in a document whose overall topic is
    something else, so the page embedding sits far from the question. That is the
    only situation where a one-hop co-occurrence graph can beat vector ranking.

  * Category-B facts are split across two documents that share a bridge entity.
    The graph cannot traverse these — search() returns edges touching a matched
    entity, one hop only. They are here to measure that limit, not to be passed.

  * The remaining documents are distractors. They exist so that top_k_chunks=5 is
    a real constraint: 24 documents at roughly one parent chunk each means vector
    retrieval sees about a fifth of the corpus per query.

Usage:
    python scripts/make_ablation_corpus.py --out ./ablation_corpus
"""
import argparse
from pathlib import Path

DOCS: dict[str, str] = {}

# ── Product and company documents (on-topic, easily retrieved) ────────────────

DOCS["01-company-overview.md"] = """\
# Meridian Labs — Company Overview

Meridian Labs builds observability and logistics software for mid-market operators.
The company was founded in 2019 and is headquartered in Lisbon, with satellite
engineering offices in Montreal and Kraków.

Meridian Labs ships four products. Halcyon is the shipment-tracking platform and
remains the largest line by revenue. Aurora is the anomaly-detection service that
grew out of an internal tool. Beacon is the customer-facing status page product.
Cirrus is the newest line, a data-residency and compliance layer sold as an add-on
to the other three.

Roughly 140 people work at Meridian Labs. Engineering accounts for a little over
half of headcount and is organised into four product teams plus a shared platform
team. The company has been profitable since 2022 and has not raised outside capital
since its seed round.
"""

DOCS["02-product-halcyon.md"] = """\
# Halcyon

Halcyon is the shipment-tracking platform at Meridian Labs. It ingests carrier
events, normalises them across providers, and exposes a single timeline per
shipment. Customers integrate over a REST API or a webhook feed.

The Halcyon support SLA is four hours for first response on severity-one issues and
one business day for everything else. Severity-one is defined as a total loss of
event ingestion affecting a whole account. The SLA applies during the customer's
local business hours unless they hold a premium support contract, which extends it
to twenty-four hours a day.

Halcyon runs in three regions. Event ingestion is designed to degrade to a queue
rather than reject writes, so a regional outage delays timeline updates instead of
dropping carrier events outright.
"""

DOCS["03-product-aurora.md"] = """\
# Aurora

Aurora is the anomaly-detection service. It watches the event streams flowing
through Halcyon and raises alerts when a shipment's progress diverges from the
pattern its lane usually follows.

Aurora began as an internal tool for the support team, who used it to find stuck
shipments before customers noticed them. It was made generally available in 2023
after a year of internal use.

The Aurora team owns both the model-training pipeline and the alert-delivery path.
Models are retrained weekly against the previous ninety days of events. Alerts are
delivered through the same webhook infrastructure Halcyon uses, which keeps the
integration surface small for customers already on Halcyon.
"""

DOCS["04-product-beacon.md"] = """\
# Beacon

Beacon is the customer-facing status page product. It lets a Meridian Labs customer
publish shipment status to their own end customers without building a portal.

Beacon renders a branded page per shipment, updated from the Halcyon timeline. It
supports custom domains, per-account theming, and a configurable set of milestones
so an operator can hide internal handoffs their end customers do not need to see.

Beacon is deliberately the simplest product in the catalogue. It has no write path:
everything it displays comes from Halcyon, and it holds no data of its own beyond
theming configuration. This is why Beacon has never been the subject of a
data-residency review even though it is the most widely deployed product.
"""

DOCS["05-product-cirrus.md"] = """\
# Cirrus

Cirrus is the data-residency and compliance add-on. It lets customers pin their
data to a named region and produces the audit artefacts their own auditors ask for.

Cirrus is sold as an add-on rather than a standalone product. A customer buys
Halcyon, Aurora, or Beacon first, then adds Cirrus when a compliance requirement
appears. Attach rate has been strongest in regulated logistics and in health
adjacent shipping.

The Cirrus roadmap for the coming year is dominated by evidence automation: turning
the manual export process into something a customer's auditor can pull themselves.
The team is small relative to the other product lines and leans on the shared
platform team for infrastructure work.
"""

# ── Team and directory documents ─────────────────────────────────────────────

DOCS["06-team-platform.md"] = """\
# Platform Team

The shared platform team owns build tooling, the deployment pipeline, and the
service mesh that the four product teams deploy onto. It does not own any
customer-facing surface.

Marcus Feld leads Project Aurora and sits with the platform team two days a week,
because Aurora's training pipeline is the heaviest consumer of shared compute. That
arrangement has held since Aurora went generally available.

Platform work is prioritised quarterly against requests from the product teams.
The current quarter is dominated by the migration off the legacy build cache, which
has been the largest single source of CI flakiness for the last three quarters.
"""

DOCS["07-team-directory.md"] = """\
# Engineering Team Directory

Engineering at Meridian Labs is organised into four product teams and one shared
platform team.

The Halcyon team is the largest, with Yuki Tanabe and Samuel Achebe among its
senior engineers. The Aurora team is led by Marcus Feld. The Beacon team is the
smallest and is currently staffed by Nora Lindgren and two contractors. The Cirrus
team draws heavily on Dana Okonkwo for compliance expertise.

Priya Raghunathan is the engineering manager for the Halcyon and Beacon teams.
Elena Vasquez runs the platform team.

This directory lists reporting structure only. It is deliberately not a contact
sheet — office locations, working hours, and time zones live in the travel and
expense policy, which is the document that has to stay current for finance reasons.
"""

# ── Policy documents — Category A facts are buried in these ──────────────────

DOCS["08-remote-work-policy.md"] = """\
# Remote Work Policy

Meridian Labs is remote-first. There is no requirement to attend an office on any
particular day, and no team may make office attendance a condition of a role.

Employees may work from any country where Meridian Labs has an established payroll
entity. Working from a country outside that list is permitted for up to thirty days
in a rolling twelve-month period, after which the employee must either return or
work with People Ops on a permanent arrangement.

Core collaboration hours are 13:00 to 16:00 UTC. Meetings outside those hours
require the agreement of everyone invited. Teams spanning more than six hours of
time zone difference are expected to run asynchronously by default and to record
any meeting that a team member cannot attend live.

Equipment is provided regardless of location. Home office stipends are reviewed
annually and are the same amount everywhere, deliberately not adjusted for local
cost of living.
"""

DOCS["09-travel-expense-policy.md"] = """\
# Travel and Expense Policy

All travel over 400 EUR requires manager approval in advance. Anything below that
threshold can be expensed after the fact with a receipt.

Economy fare is the default for flights under six hours. Premium economy is
permitted above six hours, and business class requires director approval regardless
of duration. Rail is preferred over air on any route where the journey is under
five hours door to door.

Per-diem rates are set per city and reviewed each January. The current schedule
covers Lisbon, Montreal, Reykjavík, Nairobi, Tallinn, and Osaka.

Because per-diems are set per city, this document also carries the location of
record for anyone whose home city differs from their team's office. Priya
Raghunathan is based in Kraków. Samuel Achebe is based in Nairobi. Both are
reimbursed at their home-city rate rather than their team's office rate.

Receipts must be submitted within thirty days. Expenses submitted after ninety days
require a written exception.
"""

DOCS["10-oncall-rotation.md"] = """\
# On-Call Rotation

Each product team runs its own on-call rotation. Platform runs a separate rotation
covering shared infrastructure.

Rotations are one week long, handed over on Tuesday mornings rather than Monday so
that a handover never lands on a public holiday. No engineer may be on call for
more than one week in four.

Escalation from a product rotation to platform is expected, not exceptional. The
platform on-call is the second line for anything touching the mesh, the build
pipeline, or shared compute.

Account-specific escalation paths matter during severity-one incidents. Vantage
Freight is the largest Halcyon customer by event volume and has a named escalation
contact who must be paged directly rather than through the normal support queue.
Northwind Logistics and Delta Health follow the standard path.

Compensation for on-call is a flat weekly rate plus time off in lieu for any night
disturbed.
"""

DOCS["11-security-audit-2024.md"] = """\
# Security Audit — 2024

The annual external security audit ran over six weeks and covered all four product
lines plus shared infrastructure.

Two medium findings were raised. The first concerned overly broad service-account
permissions in the deployment pipeline, since remediated by the platform team. The
second concerned log retention exceeding the documented policy in one region, which
was a configuration drift rather than a design fault.

No high or critical findings were raised. The auditors specifically noted the
separation between Beacon's read-only surface and the Halcyon write path as a
strength.

Remediation ownership was assigned at the closing meeting. Tobias Lindqvist leads
the Cirrus team and took ownership of the log-retention finding, since the
retention configuration is part of the Cirrus residency surface. Elena Vasquez took
the service-account finding on behalf of platform.

The next audit is scheduled for the same window next year.
"""

DOCS["12-budget-fy2024.md"] = """\
# Budget — FY2024

Engineering budget is allocated per team and reviewed at the midpoint of the year.

The largest single line is cloud spend, which is billed to the platform team and
recharged to product teams on usage. Aurora is the heaviest consumer because of the
weekly retraining pipeline, and its recharge has grown faster than any other line
for three consecutive quarters.

Headcount is the second largest line. Four engineering roles are open, weighted
toward Cirrus, which is the smallest team relative to its roadmap.

Travel and events are a small fraction of the total. Each team is allocated one
offsite per year. The Aurora team holds its annual offsite in Reykjavík, which has
been the arrangement since the team formed. Other teams rotate between the Lisbon
and Montreal offices.

Tooling and software licences are flat year over year following the consolidation
of three overlapping observability vendors into one contract.
"""

DOCS["13-onboarding-checklist.md"] = """\
# Onboarding Checklist — New Engineers

This checklist covers the first two weeks. The hiring manager owns it; People Ops
owns anything involving payroll or equipment.

Before day one: laptop ordered and shipped, accounts provisioned in the identity
provider, and the new starter added to their team's on-call rotation as a shadow.

Day one: identity provider enrolment, two-factor setup, and a walkthrough of the
deployment pipeline. The new engineer should deploy a no-op change to staging on
their first day; this is deliberate, and the pipeline is built to make it safe.

Week one: pair with two different engineers on the team, read the postmortems from
the last two quarters, and complete the data-handling training.

Week two: pick up a scoped first issue. Shadow one on-call handover.

Payroll enrolment is handled centrally. Meridian Labs runs payroll through Solvent
Bank for all euro-denominated entities, and the new starter's details must reach
People Ops before the fifteenth of the month to make that month's run.
"""

# ── Second-hop documents for Category B ──────────────────────────────────────

DOCS["14-people-relocations.md"] = """\
# Relocations — Approved

This document records approved permanent relocations. It exists so that per-diem
rates, payroll entity, and time zone expectations can be updated together.

Tobias Lindqvist relocated to Tallinn in 2023. The move followed the opening of the
Estonian payroll entity and was the first permanent relocation into that entity.

Yuki Tanabe relocated to Osaka in 2024. This was the first relocation outside the
European entities and required a new payroll arrangement, which took most of a
quarter to establish.

Two further relocations are pending and are not recorded here until payroll is in
place.

Relocation support covers moving costs, three months of temporary accommodation,
and the difference in per-diem rate for the first year. It does not cover tax
advice, which employees arrange themselves and expense up to a fixed cap.
"""

DOCS["15-hiring-history.md"] = """\
# Hiring History

Meridian Labs grew from eleven people at the start of 2020 to roughly 140 today.
Growth has been steady rather than stepped, with no single large hiring push.

Marcus Feld joined Meridian Labs in 2021 as a senior engineer and moved into the
Aurora lead role when the product was spun out of the internal tool.

Elena Vasquez joined in 2020, making her one of the longest-tenured engineers.
Dana Okonkwo joined in 2022 from a compliance background rather than an engineering
one, which is why the Cirrus team leans on her for audit work.

Nora Lindgren and Samuel Achebe both joined in 2023.

Attrition has been low. The company has lost four engineers in five years, three of
whom left for reasons unrelated to the role.
"""

# ── Distractors — entity-dense, on adjacent topics ───────────────────────────

DOCS["16-customer-northwind.md"] = """\
# Customer Profile — Northwind Logistics

Northwind Logistics is a regional freight operator running roughly 4,000 shipments
a week across twelve depots.

Northwind uses Halcyon for tracking and Beacon for end-customer status pages. They
evaluated Aurora during a trial but did not convert, citing alert volume during
seasonal peaks.

The account has been stable since 2022. Integration is over the webhook feed rather
than the REST API, which is unusual for an account of that size and reflects the
age of their internal systems.

Renewal is annual, in March. The account has never escalated a severity-one issue.
"""

DOCS["17-customer-delta-health.md"] = """\
# Customer Profile — Delta Health

Delta Health ships temperature-controlled medical supplies and is the most
compliance-sensitive account in the book.

Delta Health uses Halcyon, Aurora, and Cirrus. The Cirrus attach was the first in
the health-adjacent segment and drove several of the residency features now sold
generally.

Alert thresholds are tuned tighter than the Aurora default because a delayed
shipment has a different cost profile for them than for a general freight operator.

The account renews in September. Their auditors request evidence twice a year,
which is the workload the Cirrus evidence-automation roadmap is aimed at reducing.
"""

DOCS["18-postmortem-q1.md"] = """\
# Postmortem — Q1 Ingestion Delay

A configuration change to the shared service mesh caused Halcyon event ingestion to
back up for roughly three hours.

The change was intended to tighten timeouts on internal calls. It was applied
mesh-wide rather than to the intended namespace. Halcyon's ingestion path made an
internal call that legitimately exceeded the new timeout under load, so the path
began failing closed.

Detection was slower than it should have been because the queue depth alarm was
tuned for a burst, not a sustained rise. Aurora raised anomalies from the resulting
timeline gaps before the ingestion alarm fired, which is how the on-call engineer
found it.

Two actions followed: namespace-scoped mesh changes are now enforced, and the queue
depth alarm has a sustained-rise condition alongside the burst condition.
"""

DOCS["19-postmortem-q3.md"] = """\
# Postmortem — Q3 Status Page Outage

Beacon status pages served stale content for approximately ninety minutes.

The cache in front of Beacon continued serving after the upstream Halcyon timeline
API began returning errors, which is the intended behaviour. What was not intended
was the absence of any staleness indicator, so end customers saw confident but
outdated shipment states.

No data was lost and no writes were affected, Beacon having no write path.

The action was to surface staleness in the rendered page once content exceeds a
threshold age, and to alert on cache age rather than only on upstream errors.
"""

DOCS["20-engineering-standards.md"] = """\
# Engineering Standards

Services are deployed through the shared pipeline. There is no supported path for
deploying outside it.

Every service declares its dependencies explicitly. Implicit reliance on another
team's service is treated as a defect regardless of whether it currently works.

Changes reach production through staging with no manual gate. The gate is the test
suite and the canary window, not a human approval step. This is deliberate: manual
approval steps were removed in 2022 after they were found to add delay without
catching defects.

Rollback must be possible within five minutes for any service. Where a change is
not safely reversible, such as a schema migration, it is split into reversible
steps.
"""

DOCS["21-data-retention.md"] = """\
# Data Retention

Carrier event data is retained for twenty-four months, after which it is aggregated
and the raw events are deleted.

Aurora training data is a derived subset and follows the same clock as the events
it derives from. Retraining against events older than the retention window is not
possible by design.

Audit logs are retained for seven years to meet the requirements Cirrus customers
inherit from their own regulators. This is the one category where retention is
longer than the operational need.

Customer-configurable retention is a Cirrus feature. Customers without Cirrus get
the default schedule and cannot change it.
"""

DOCS["22-vendor-list.md"] = """\
# Approved Vendors

Cloud infrastructure is a single provider by deliberate choice; multi-cloud was
evaluated in 2022 and rejected as cost without benefit at current scale.

Observability tooling was consolidated from three vendors to one during FY2024.
The consolidation removed roughly a third of the tooling line.

Identity is provided by a single external identity provider, which is also the
enrolment point in the onboarding checklist.

Payment processing for customer invoices runs through a separate provider from the
one handling employee payroll, deliberately, so that a failure in one does not
block the other.

Vendor reviews happen annually alongside the security audit.
"""

DOCS["23-quarterly-metrics.md"] = """\
# Quarterly Metrics

Event ingestion volume grew 18 percent quarter over quarter, driven mostly by
existing accounts rather than new logos.

Halcyon remains the largest revenue line. Cirrus grew fastest in percentage terms
from a small base, with attach rate rather than new logos accounting for most of
the growth.

Severity-one incident count was two, both covered by published postmortems. Mean
time to detection improved following the Q1 alarm changes.

Support ticket volume was flat despite the ingestion growth, which the support team
attributes to Aurora catching stuck shipments before customers report them.

Open engineering roles stood at four at quarter end, unchanged.
"""

DOCS["24-support-escalation.md"] = """\
# Support Escalation

Tier one handles account configuration, integration questions, and anything with a
documented answer. Tier two handles suspected defects and anything requiring log
inspection.

Escalation to engineering happens through the product team's on-call rotation, not
directly to named engineers. Paging a named engineer outside the rotation is
treated as an incident-process failure even when it resolves the issue.

Severity is set by customer impact, not by cause. A total ingestion failure for one
account is severity one for that account regardless of how narrow the cause is.

Premium support contracts change response times but not the escalation path.
"""


# ── procedural distractors ───────────────────────────────────────────────────
#
# 24 designed documents are not enough on their own: three of them (01 Company
# Overview, 07 Team Directory, 15 Hiring History) are generic enough to match any
# question, so they win 2-3 of the 5 retrieval slots every time and the target page
# has to fight for what is left. Measured coverage was 22% per query, and 10 of 12
# questions had their target page retrieved regardless of the question.
#
# Distractors fix that by making the target page compete. They must be plausible
# competitors — same domain, same register, entity-dense — or vector search will
# never rank them and they will change nothing.
#
# Entity pools below are deliberately DISJOINT from the designed documents. A
# generated document must never contain a target fact or a target entity, or it
# would create a second path to the answer and corrupt the measurement.

_D_PEOPLE = [
    "Anneke Vos", "Rafael Duarte", "Mira Solberg", "Kwame Boateng", "Ingrid Halvorsen",
    "Tomas Brenner", "Leila Nasser", "Viktor Marek", "Sinead Doyle", "Hiroto Sakamoto",
    "Camille Ferrand", "Otto Lindberg", "Fatima Zahra", "Ruben Castillo", "Agnes Whitlock",
    "Jonas Ekstrom", "Priyanka Menon", "Callum Reid", "Zofia Nowak", "Emeka Nwosu",
]
_D_CITIES = [
    "Porto", "Gdansk", "Turin", "Bergen", "Cork", "Utrecht", "Brno", "Malmo",
    "Valencia", "Ghent", "Aarhus", "Ljubljana",
]
_D_ORGS = [
    "Calder Freight", "Ostrava Haulage", "Pinnacle Cold Chain", "Bramble Retail",
    "Kestrel Parcel", "Aldercroft Group", "Fenwick Distribution", "Marlow Bulk",
    "Sandhurst Logistics", "Trellis Foods", "Verity Pharma", "Whitlock Marine",
]
_D_SYSTEMS = [
    "Ledger", "Pathfinder", "Quarry", "Sentinel", "Tidewater", "Verge",
    "Lantern", "Foundry", "Meadow", "Ripple",
]

_D_TEMPLATES = [
    ("Integration Review — {org}, {quarter}",
     "{org} completed integration review in {quarter}. The account connects through the "
     "webhook feed and was onboarded by {person} over roughly six weeks.\n\n"
     "Event volume sits in the mid hundreds per day, which places {org} in the smaller "
     "half of the book. Their internal system, {system}, predates the integration and "
     "maps carrier codes differently, so a translation layer was needed.\n\n"
     "{person2} raised one open item: the account has no staging environment of its own, "
     "so integration changes are validated directly against production traffic during a "
     "low-volume window. This is tracked but not considered blocking.\n\n"
     "Renewal falls in {quarter2}. No escalations have been raised on this account."),
    ("Working Group — {system}, {quarter}",
     "The {system} working group met in {city} in {quarter}. Attendance was eight people "
     "across three teams.\n\n"
     "{person} presented the current state. The group agreed that {system} has outgrown "
     "its original scope and that the boundary with adjacent tooling is now unclear "
     "enough to cause duplicated work.\n\n"
     "{person2} argued for consolidation rather than a rewrite, on the grounds that the "
     "cost of the current arrangement is coordination overhead rather than defects. That "
     "position carried.\n\n"
     "Actions: document the current boundary, identify duplicated surface, and return "
     "with a consolidation proposal in {quarter2}. No headcount was requested."),
    ("Incident Review — {system} degradation, {quarter}",
     "{system} degraded for roughly forty minutes in {quarter}. Customer impact was "
     "limited to delayed reporting; no events were lost.\n\n"
     "The trigger was a scheduled job overlapping with a retention sweep, doubling load "
     "on a shared index. {person} was on call and mitigated by pausing the sweep.\n\n"
     "Detection came from a customer report rather than an alarm, which {person2} noted "
     "as the more serious finding. The relevant metric was being collected but not "
     "alerted on.\n\n"
     "Two actions followed: the sweep and the scheduled job are now mutually exclusive, "
     "and the metric has an alarm. Both closed in {quarter2}."),
    ("Vendor Assessment — {org}, {quarter}",
     "{org} was assessed in {quarter} as a potential provider. The assessment covered "
     "security posture, data handling, and commercial terms.\n\n"
     "{person} led the review. Security posture was adequate: current certifications, "
     "reasonable incident history, and a documented disclosure process.\n\n"
     "Data handling raised one concern. {org} processes in a single region with no "
     "documented path to change it, which conflicts with commitments made to customers "
     "in regulated segments.\n\n"
     "{person2} recommended proceeding only for workloads with no residency requirement. "
     "The assessment was accepted on that basis and is due for review in {quarter2}."),
    ("Team Update — {city} office, {quarter}",
     "The {city} office has grown to fourteen people, of whom nine are engineers.\n\n"
     "{person} moved into a lead role this quarter. The office runs its own weekly "
     "planning session rather than joining the main one, a consequence of time zone "
     "spread rather than a deliberate split.\n\n"
     "{person2} raised that new starters in {city} take noticeably longer to make their "
     "first production change than those in other offices. The cause appears to be "
     "access provisioning rather than anything about the work itself.\n\n"
     "Desk capacity is sufficient until {quarter2}. No further hiring is planned for "
     "this location in the current cycle."),
    ("Quarterly Account Summary — {org}, {quarter}",
     "{org} closed {quarter} with volume up modestly on the prior quarter.\n\n"
     "Support contact was light: four tickets, none escalated beyond tier one. Two "
     "concerned reporting exports and two concerned user administration.\n\n"
     "{person} holds the relationship. The most recent business review surfaced interest "
     "in the reporting roadmap, particularly scheduled exports, which {org} currently "
     "works around with a script against the API.\n\n"
     "{person2} noted their {system} migration will change the integration surface in "
     "{quarter2}, and that the account should be flagged for technical review before "
     "then rather than after."),
]

_QUARTERS = ["Q1 2023", "Q2 2023", "Q3 2023", "Q4 2023",
             "Q1 2024", "Q2 2024", "Q3 2024", "Q4 2024"]


def _slug(text: str) -> str:
    keep = [c.lower() if c.isalnum() else "-" for c in text]
    out = "".join(keep)
    while "--" in out:
        out = out.replace("--", "-")
    return out.strip("-")


def build_distractors(count: int, seed: int = 20260822) -> dict[str, str]:
    """Generate `count` filler documents from disjoint entity pools."""
    import random

    rng = random.Random(seed)
    docs: dict[str, str] = {}
    used_titles: set[str] = set()
    n = 0

    while len(docs) < count:
        n += 1
        if n > count * 20:            # pools exhausted; stop rather than spin
            break
        title_tpl, body_tpl = rng.choice(_D_TEMPLATES)
        person, person2 = rng.sample(_D_PEOPLE, 2)
        quarter, quarter2 = rng.sample(_QUARTERS, 2)
        fields = {
            "org": rng.choice(_D_ORGS),
            "system": rng.choice(_D_SYSTEMS),
            "city": rng.choice(_D_CITIES),
            "person": person,
            "person2": person2,
            "quarter": quarter,
            "quarter2": quarter2,
        }
        title = title_tpl.format(**fields)
        if title in used_titles:
            continue
        used_titles.add(title)
        idx = len(docs) + 1
        docs[f"d{idx:03d}-{_slug(title)}.md"] = f"# {title}\n\n{body_tpl.format(**fields)}\n"

    return docs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="./ablation_corpus", help="output directory")
    ap.add_argument("--distractors", type=int, default=200,
                    help="procedurally generated filler documents (0 = designed docs only). "
                         "Default 200 puts coverage near 2%% per query.")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_docs = dict(DOCS)
    if args.distractors > 0:
        generated = build_distractors(args.distractors)
        if len(generated) < args.distractors:
            print(f"Note: entity pools yielded {len(generated)} unique distractors "
                  f"(asked for {args.distractors}).")
        all_docs.update(generated)

    for name, body in all_docs.items():
        (out / name).write_text(body, encoding="utf-8")

    words = sum(len(b.split()) for b in all_docs.values())
    designed = len(DOCS)
    print(f"Wrote {len(all_docs)} documents to {out.resolve()}")
    print(f"  {designed} designed (fact placement is the experiment)")
    print(f"  {len(all_docs) - designed} procedural distractors (disjoint entity pools)")
    print(f"~{words:,} words, ~{words * 4 // 3:,} tokens total")
    print(f"Expected coverage at top_k_chunks=5: ~{5 / len(all_docs) * 100:.1f}% per query")
    print()
    print("Next:")
    print(f"  knowa index {out} --name \"Ablation Corpus\"")
    print(f"  TOP_K_CHUNKS=5 python scripts/diagnose_retrieval.py --source \"Ablation Corpus\"")
    print(f"  TOP_K_CHUNKS=5 python scripts/preflight_ablation.py --source \"Ablation Corpus\"")
    print(f"  TOP_K_CHUNKS=5 python scripts/run_ablation.py --source \"Ablation Corpus\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
