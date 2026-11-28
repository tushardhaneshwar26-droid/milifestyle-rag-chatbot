"""
Hardcoded 3-page sample knowledge base for Direct Selling — MiLifestyle Marketing Global Pvt. Ltd.

Note: This is an illustrative 3-page reference handbook designed for demonstrating
grounded Retrieval-Augmented Generation (RAG) with FAISS, OpenAI embeddings, and DeepSeek.
"""

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class DocumentPage:
    page_number: int
    title: str
    section: str
    content: str


DOCUMENT_TITLE = "MiLifestyle Marketing Global Pvt. Ltd. — Independent Distributor & Compliance Handbook (Sample 3-Page Edition)"

DOCUMENT_PAGES: List[DocumentPage] = [
    DocumentPage(
        page_number=1,
        title="Page 1: Company Overview, Direct Selling Model & Brand Portfolio",
        section="Company Overview & Product Brands",
        content="""MILIFESTYLE MARKETING GLOBAL PVT. LTD. — REFERENCE HANDBOOK (SAMPLE EDITION)
PAGE 1 OF 3: COMPANY OVERVIEW, DIRECT SELLING FRAMEWORK & PRODUCT BRANDS

1.1 About MiLifestyle & Direct Selling Model
MiLifestyle Marketing Global Pvt. Ltd. ("MiLifestyle") is an India-based Direct Selling company operating in alignment with the Consumer Protection (Direct Selling) Rules, 2021. Headquartered in Chennai, Tamil Nadu, MiLifestyle operates regional distribution centers in Bengaluru, Mumbai, New Delhi, Hyderabad, and Kolkata. Under the direct selling model, products move directly from company-authorized distribution hubs to Independent Distributors (IDs) and end consumers, removing traditional multi-layer wholesale and retail middlemen.

1.2 Zero-Fee Enrollment & Anti-Pyramid Commitment
Registering as an Independent Distributor with MiLifestyle carries zero enrollment fee (INR 0 registration cost). There is no mandatory starter kit, compulsory product bundle, or minimum upfront inventory purchase required to join. All distributor commissions and bonuses are strictly derived from genuine retail product sales and verified Business Volume (BV). Recruitment-only payouts or money-circulation practices are strictly forbidden under company policy.

1.3 Core Product Brands & Flagship Portfolio
MiLifestyle markets six core proprietary product lines across wellness, personal care, nutrition, kitchen staples, and agriculture:
- Elements Wellness: An AYUSH-compliant Ayurvedic and herbal healthcare range. Flagship products include Liv-A-Gain (liver health tonic), Multi-Gard Blood Purifier, Immuno-3 Plus capsules, Daily Detox capsules, Fit & Slim weight management mix, Fealing Liquid, and Wound Healing Cream.
- On & On: Daily nutrition and vitality formulations led by 9E5 Premium Health Drink (a high-ORAC antioxidant botanical and fruit blend), NutriLife protein and micronutrient powder, Spirulina Gold, Maha Bhringraj Hair Oil, and Champi Champion Oil.
- MiHome: Household hygiene and everyday home care essentials, including MiHome Dishwash Concentrate, Liquid Laundry Detergent, Multi-Surface Disinfectant, and Herbal Bath Soap.
- Aahaar: Kitchen and culinary essentials such as Aahaar Assam CTC Tea, Premium Filter Coffee, Turmeric Powder, Red Chilli Powder, and Garam Masala.
- Indiagro: Eco-friendly agricultural and crop-nutrition solutions including Grow Magic Advance (plant growth promoter), Bhumi Astra (soil conditioner), and Spraywell (non-ionic agricultural adjuvant).
- NewStar: Skincare, grooming, and personal lifestyle products including NewStar Anti-Aging Cream, Aloe Vera Gel, Charcoal Face Wash, and Sunscreen SPF 50.""",
    ),
    DocumentPage(
        page_number=2,
        title="Page 2: Onboarding, Compensation Structure, Ranks & Payout Rules",
        section="Compensation, Ranks & Payouts",
        content="""PAGE 2 OF 3: DISTRIBUTOR ONBOARDING, COMPENSATION STRUCTURE, RANKS & PAYOUT RULES

2.1 Eligibility & KYC Onboarding Requirements
To enroll as an Independent Distributor, an applicant must be an Indian resident aged 18 years or older. Mandatory KYC documents include a valid PAN card, Aadhaar card (or government-issued address proof), active Indian mobile number, email address, and a personal Indian bank account for NEFT/IMPS transfers. KYC verification must be completed within 15 calendar days of registration before commission payouts can be released.

2.2 Pricing, Business Volume (BV) & Point Value (PV)
- MRP (Maximum Retail Price): The final consumer price printed on the product pack, inclusive of GST.
- DP (Distributor Price): The discounted wholesale price paid by registered distributors, generally 10% to 25% below MRP depending on category (for example, approximately 20% retail margin on Elements Wellness and On & On, and 10% to 15% on Aahaar culinary staples).
- BV (Business Volume): The commissionable value assigned to each product (typically 50% to 75% of DP excluding GST) used to calculate team bonuses.
- PV (Point Value): A milestone tracking metric where 1 PV equals 100 BV.

2.3 Two-Organization Sales Structure & Weekly Payout Cycle
Each distributor builds two sales organizations: Organization 1 (Org 1) and Organization 2 (Org 2).
- Retail Profit: Earned immediately as the 10% to 25% difference between DP and MRP on direct consumer sales.
- Sales Turnover Bonus (Matching Bonus): Paid at 12% on the matched Business Volume (BV) between Org 1 and Org 2 (calculated on the lower-volume organization's weekly BV).
- Weekly Closing & Disbursement: The weekly sales cycle closes every Friday at 11:59 PM IST, and verified payouts are transferred via NEFT/IMPS on the following Wednesday.
- Minimum Threshold & TDS: The minimum payout release threshold is INR 500; smaller balances automatically carry forward to subsequent cycles. Tax Deducted at Source (TDS) is 5% for PAN-verified distributors under Section 194H and 20% if PAN is missing or invalid. No administrative processing fee is charged on weekly bank transfers.

2.4 Rank Progression, Leadership Funds & Weekly Cap
Ranks advance based on cumulative matched BV across Org 1 and Org 2:
- Team Coordinator (TC): 5,000 matched BV.
- Area Team Coordinator (ATC): 25,000 matched BV.
- Zonal Team Coordinator (ZTC): 75,000 matched BV.
- Star Pearl: 2,00,000 matched BV; unlocks the 2% Leadership Development Bonus.
- Star Silver: 5,00,000 matched BV; qualifies for the Domestic Travel Fund (2% company BV pool).
- Star Gold: 12,00,000 matched BV; qualifies for the Car Fund (2.5% pool), provided the distributor completes 500 self-BV in monthly repurchase volume.
- Star Diamond: 25,00,000 matched BV; unlocks the 3% Royal Royalty Pool and House Fund (2% pool). To keep the compensation plan sustainable, weekly Sales Turnover Bonus payouts are capped at INR 2,10,000 per distributor ID.
- Royal Crown & Crown Ambassador: 50,00,000 and 1,00,00,000 matched BV respectively, with annual global convention recognition.""",
    ),
    DocumentPage(
        page_number=3,
        title="Page 3: Consumer Protection, Buyback Policy, Code of Conduct & Grievance Redressal",
        section="Compliance, Buyback & Grievances",
        content="""PAGE 3 OF 3: CONSUMER PROTECTION, BUYBACK POLICY, CODE OF CONDUCT & GRIEVANCE REDRESSAL

3.1 30-Day Cooling-Off & Distributor Buyback Policy
Newly enrolled Independent Distributors have a 30-calendar-day cooling-off period from the date of accepting the Distributor Agreement to cancel their registration without any penalty.
- 100% Refund Window (Days 1 to 30): Unopened, undamaged, factory-sealed, and currently marketable products returned within 30 days of the invoice date receive a 100% refund of the Distributor Price paid (adjusted for applicable GST credit notes).
- 90% Exit Buyback Window (Days 31 to 90): Exiting distributors returning unopened, marketable inventory between 31 and 90 days from the invoice date receive a 90% refund after a 10% handling and restocking deduction.
- Ineligible Items: Products older than 90 days from invoice, expired or near-expiry batches, tampered packs, or broken seals are not eligible for buyback.

3.2 15-Day Retail Customer Satisfaction Guarantee
Every retail consumer buying directly from an Independent Distributor must be issued a printed or digital Customer Order Receipt showing the distributor's ID and contact details. If a retail customer is dissatisfied with product quality, they may claim a replacement or full refund within 15 calendar days of the invoice date, provided at least 75% of the product remains in its original container along with the original invoice.

3.3 Code of Conduct & Strictly Prohibited Practices
All MiLifestyle distributors must adhere to the following non-negotiable ethical rules:
1. No Disease-Cure Claims: Distributors must never claim that Elements Wellness, On & On, or any other MiLifestyle product cures, treats, or prevents medical diseases such as diabetes, cancer, or cardiovascular conditions. Only approved nutritional and general wellness descriptions are permitted.
2. No False Income Guarantees: Presenting top-earner payouts as guaranteed earnings or making misleading lifestyle promises is strictly prohibited.
3. Ban on Unauthorized E-Commerce Marketplaces: Selling or listing MiLifestyle products on third-party marketplaces (including Amazon, Flipkart, Meesho, or unauthorized portals) or undercutting DP/MRP pricing is a severe violation that leads to immediate ID suspension and termination.
4. No Cross-Sponsoring or Duplicate IDs: Inducing an active distributor or their spouse to switch sponsor lines or hold multiple IDs is barred. A mandatory 6-month cooling period of total inactivity is required before re-enrolling under a different sponsor.

3.4 Grievance Redressal Mechanism & SLA Timelines
Distributors and retail consumers may file grievances through the official MiLifestyle Grievance Portal (grievance@milifestyle-demo.in) or via the toll-free helpline 1800-000-6454 (Monday to Saturday, 9:30 AM to 6:30 PM IST).
- Acknowledgment SLA: Every complaint receives a unique tracking ticket within 48 hours.
- Resolution SLA: Product return and refund disputes are resolved within 15 working days. All other payout, KYC, or compliance grievances are resolved by the Nodal Officer within 30 calendar days. Unresolved escalations may be reviewed by the 3-member Independent Compliance Review Committee.""",
    ),
]


SAMPLE_QUESTIONS: List[dict] = [
    {
        "label": "Product Brands & Flagships",
        "question": "What are the six product brands under MiLifestyle and give two example products from Elements Wellness and Indiagro?",
    },
    {
        "label": "Payout Cycle & TDS",
        "question": "When does the weekly sales cycle close, when are payouts sent, and what happens if a distributor has no PAN card?",
    },
    {
        "label": "Rank & Car Fund Rules",
        "question": "How much matched BV is needed for Star Gold, what fund does it unlock, and what monthly repurchase rule applies?",
    },
    {
        "label": "Buyback at 20 vs 60 Days",
        "question": "Compare the distributor buyback refund if unopened products are returned 20 days after invoice versus 60 days after invoice.",
    },
    {
        "label": "Amazon / Marketplace Rule",
        "question": "Can a MiLifestyle distributor sell Elements Wellness products on Amazon or Flipkart? What is the penalty?",
    },
    {
        "label": "Grievance SLA & Customer Return",
        "question": "Within how many days can a retail customer return a product, how much product must remain, and what are the grievance resolution SLAs?",
    },
    {
        "label": "Out-of-Context Test (Refusal)",
        "question": "Who is the current CEO of MiLifestyle and what was their FY 2024-25 revenue in crores?",
    },
]
