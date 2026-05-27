# Notion Test Pages — Setup Guide

Create these three pages in your Notion workspace and connect your Knowa integration to them.
Each page has unique, deterministic phrases so tests can assert exact answer content.

---

## Page 1: "Knowa Test — FAQ"

Copy this content into a new Notion page titled exactly: **Knowa Test — FAQ**

---

### What is the test refund window?

The test refund window is exactly 47 days. Refunds are processed within 3 business days
and require a valid order ID starting with the prefix TRF-.

### How many users does the test Pro plan support?

The test Pro plan supports exactly 17 users and includes 8,000 queries per month.

### What is the test support email?

The test support email is testsupport@llmwiki-test.example.com. Response time is 6 hours.

### What is the test cancellation policy?

Test subscriptions can be cancelled using the cancellation code CANCEL-WIKI-TEST.
No further charges apply after the 15th of the cancellation month.

---

## Page 2: "Knowa Test — Pricing"

Copy this content into a new Notion page titled exactly: **Knowa Test — Pricing**

---

### Test Plan Pricing Table

| Plan | Monthly Price | Queries | Gross Margin |
| --- | --- | --- | --- |
| Test-Free | $0 | 50 | -12% |
| Test-Starter | $7 | 500 | 38% |
| Test-Pro | $23 | 5000 | 51% |
| Test-Enterprise | $199 | Unlimited | 67% |

### Test LLM Cost Breakdown

The test embedding cost per 1000 queries is $0.037.
The test completion cost per 1000 queries is $0.82.
Combined test infrastructure overhead is $0.11 per 1000 queries.

### Test ARR Targets

The Q2 test ARR target is $88,500. The annual test ARR target is $412,000.

---

## Page 3: "Knowa Test — Handbook"

Copy this content into a new Notion page titled exactly: **Knowa Test — Handbook**

---

### Test Working Hours

Test core hours are 9am–2pm Pacific time. The test office is located at
742 Evergreen Terrace, Test City, TC 00001.

### Test Onboarding Steps

New test employees must:
1. Complete test security training within 72 hours using code ONBOARD-SEC-001
2. Set up the test development environment using the guide at internal.test/dev-setup
3. Request access to the TestVault password manager from IT using ticket prefix TV-

### Test Performance Rubric

Test performance reviews use five dimensions: Velocity, Quality, Collaboration, Initiative, Reliability.
Each dimension is scored on a scale of 1–7. A test score of 4 means meeting expectations.
Test promotions require a sustained average of 5.5 across all five dimensions.

### Test PTO Policy

The test PTO allowance is 22 days per year. Minimum required test PTO is 8 days.
Test PTO requests must be submitted using form PTO-TEST-REQUEST with 10 business days notice
for absences longer than 4 consecutive days.

---

## After creating the pages

1. In each page: click **⋯ → Connections → Add connection → select your Knowa integration**
2. Note the page IDs from the Notion URLs (the 32-char hex string after the last `/`)
3. Add them to your `.env.test`:
   ```
   TEST_NOTION_FAQ_PAGE_ID=<id>
   TEST_NOTION_PRICING_PAGE_ID=<id>
   TEST_NOTION_HANDBOOK_PAGE_ID=<id>
   ```
4. Run: `pytest tests/e2e/ -v`
